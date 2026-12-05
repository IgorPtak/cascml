"""Applying an exported model (ONNX) to candidates without MC labels, e.g. real data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import uproot

from cascml.data import BASE_COLUMNS, DataError, assign_pt_bins, check_columns, read_manifest, to_model_frame
from cascml.export import ExportError, open_session, predict_signal, sha256
from cascml.train import feature_matrix

# Key under which the metadata of an applied file is stored; distinct from samples and score files.
APPLIED_META_KEY = b"cascml_applied"
# Label of candidates whose class is unknown (real data).
UNKNOWN_LABEL = -1


def applied_path(species_dir, model_name, name):
    return Path(species_dir) / "models" / model_name / "applied" / f"{name}.parquet"


def load_onnx_models(model_dir, onnx_dir_name, manifest):
    """ONNX session per pT bin of the manifest, after checking export_meta.json against the manifest."""
    onnx_dir = Path(model_dir) / onnx_dir_name
    meta_path = onnx_dir / "export_meta.json"
    if not meta_path.is_file():
        raise ExportError(f"{meta_path} is missing; run cascml export first")
    export_meta = json.loads(meta_path.read_text())
    if export_meta["sample_hash"] != manifest["sample_hash"]:
        raise ExportError("the exported model was trained on other samples than the current manifest; export again")
    if export_meta["features"] != manifest["features"]:
        raise ExportError("features in export_meta.json differ from the manifest")
    bins = [(b["pt_lo"], b["pt_hi"]) for b in export_meta["bins"]]
    if bins != [(b["pt_lo"], b["pt_hi"]) for b in manifest["bins"]]:
        raise ExportError(f"pT bins of the exported model {bins} differ from the manifest")
    sessions = []
    for record in export_meta["bins"]:
        path = onnx_dir / record["file"]
        if sha256(path) != record["sha256"]:
            raise ExportError(f"{path} changed since export (sha256 differs); export again")
        sessions.append(open_session(path))
    return sessions, export_meta


def read_candidates(trees, cfg, species, step_size):
    """All candidates of `species`' mass window with features, meta columns, pt, charge; label = -1."""
    sp = cfg["species"][species]
    columns = [spec["column"] for spec in cfg["features"].values()]
    columns += [spec["column"] for spec in cfg["meta_columns"].values()]
    columns += list(BASE_COLUMNS)
    check_columns(trees[0], columns)
    frames = []
    for chunk, report in uproot.iterate(trees, columns, step_size=step_size, library="pd", report=True):
        ids = np.arange(report.global_entry_start, report.global_entry_stop, dtype=np.int64)
        in_window = (chunk["fMassWindows"] & (1 << sp["mass_window_bit"])) != 0
        chunk = chunk.assign(cand_id=ids, label=np.int8(UNKNOWN_LABEL))[in_window]
        frames.append(to_model_frame(chunk, cfg["features"], cfg["meta_columns"]))
    if not frames:
        raise DataError("no candidates read")
    return pd.concat(frames, ignore_index=True)


def score_candidates(df, sessions, features):
    """Add `score` (signal probability from the ONNX model of each candidate's pT bin)."""
    score = np.full(len(df), np.nan, dtype=np.float32)
    pt_bin = df["pt_bin"].to_numpy()
    for b, session in enumerate(sessions):
        rows = np.flatnonzero(pt_bin == b)
        if rows.size:
            score[rows] = predict_signal(session, feature_matrix(df.iloc[rows], features))
    return df.assign(score=score)


def apply_model(trees, cfg, species, species_dir, model_name, name, input_files):
    """Score every candidate of `trees` with the exported model; write and return the applied Parquet path."""
    species_dir = Path(species_dir)
    manifest = read_manifest(species_dir)
    model_dir = species_dir / "models" / model_name
    sessions, export_meta = load_onnx_models(model_dir, cfg["export"]["onnx_dir_name"], manifest)
    features = manifest["features"]
    df = read_candidates(trees, cfg, species, cfg["input"]["step_size"])
    df = assign_pt_bins(df, manifest["pt_bins"])  # candidates outside the bins are not scored by O2 either
    df = score_candidates(df, sessions, features).drop(columns=["label"])

    meta = {
        "model": model_name,
        "case": cfg["case"],
        "species": species,
        "sample_hash": manifest["sample_hash"],
        "features": features,
        "pt_bins": manifest["pt_bins"],
        "onnx_sha256": [b["sha256"] for b in export_meta["bins"]],
        "input_files": [str(f) for f in input_files],
    }
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), APPLIED_META_KEY: json.dumps(meta)})
    out = applied_path(species_dir, model_name, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return out, df
