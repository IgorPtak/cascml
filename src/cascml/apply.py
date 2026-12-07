"""Applying an exported model (ONNX) to candidates without MC labels, e.g. real data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cascml.data import (
    DATA_ID_OFFSET,
    SOURCE_DATA,
    DataError,
    assign_pt_bins,
    candidate_columns,
    check_columns,
    in_mass_window,
    is_background_test,
    iterate_candidates,
    passes_veto,
    read_manifest,
    read_sample,
    to_model_frame,
    uniform_from_id,
)
from cascml.export import ExportError, open_session, predict_signal, sha256
from cascml.train import feature_matrix

# Key under which the metadata of an applied file is stored; distinct from samples and score files.
APPLIED_META_KEY = b"cascml_applied"
# Hash seed offset of the validation pick (0: background downsampling, 1: test part).
VALIDATION_SEED_OFFSET = 2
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
    """All candidates of `species`' mass window with features, meta columns, pt, charge; label = -1.

    cand_id = DATA_ID_OFFSET + entry number, the same rule as for the real-data background in prepare.
    """
    sp = cfg["species"][species]
    columns = candidate_columns(cfg)
    check_columns(trees[0], columns)
    frames = []
    for chunk in iterate_candidates(trees, columns, step_size, id_offset=DATA_ID_OFFSET):
        chunk = chunk[in_mass_window(chunk, sp)].assign(label=np.int8(UNKNOWN_LABEL))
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


def training_overlap(manifest, input_files):
    """True if `input_files` are exactly the real-data files of the sample, False if they share none.

    Any other overlap (a subset, another order) would number the candidates differently from prepare,
    so the candidates used in training could not be found; raise DataError.
    """
    used = manifest.get("data_input_files", [])
    given = [str(f) for f in input_files]
    if given == used:
        return True
    if set(given) & set(used):
        raise DataError(
            "the input shares files with the real data used in training, but not exactly the same list "
            f"({used}); apply to exactly those files, or to files not used in training"
        )
    return False


def validation_pick(cand_id, fraction, seed):
    """Deterministic random choice of `fraction` of the candidates, from cand_id alone (independent hash)."""
    return uniform_from_id(cand_id, seed + VALIDATION_SEED_OFFSET) < fraction


def mark_training_candidates(df, manifest, test_size, n_folds, seed):
    """Add `in_training`, `test_part` and `in_validation` to real-data candidates also used for the samples.

    - in_training: the candidate is in the training part of the sample (folds >= 0, fold 0 included);
    - test_part: cand_id hash puts it in the test part; computed for every candidate, in and out of the
      sidebands. A random test_size share of the data at every mass: final numbers (scale 1 / test_size);
    - in_validation: a random (1 - test_size) / n_folds share of the data at every mass, never trained on:
      the sideband candidates of fold 0 (seen only by early stopping) and, among the candidates not in the
      samples (peak region, between peak and sidebands), the same share picked by a hash of cand_id.
      Used to choose thresholds, so that the test part is left for the final numbers.

    Background downsampling (bkg_fraction < 1) leaves sideband candidates out of the samples, which would
    then be picked twice as often as fold 0 suggests; in_validation is all False there.
    """
    data_rows, fold0 = [], []
    for entry in manifest["bins"]:
        sample, _ = read_sample(entry["file"], manifest["sample_hash"])
        data = sample[(sample["source"] == SOURCE_DATA) & (sample["fold"] >= 0)]
        data_rows.append(data["cand_id"])
        fold0.append(data.loc[data["fold"] == 0, "cand_id"])
    ids = df["cand_id"].to_numpy()
    in_training = df["cand_id"].isin(pd.concat(data_rows)).to_numpy()
    test_part = is_background_test(ids, test_size, seed)
    if (in_training & test_part).any():
        raise DataError("a candidate is both in training and in the test part; samples and apply disagree")
    if manifest.get("bkg_fraction", 1.0) < 1:
        in_validation = np.zeros(len(df), dtype=bool)
    else:
        in_fold0 = df["cand_id"].isin(pd.concat(fold0)).to_numpy()
        unseen = ~in_training & ~test_part
        in_validation = in_fold0 | (unseen & validation_pick(ids, 1 / n_folds, seed))
    return df.assign(in_training=in_training, test_part=test_part, in_validation=in_validation)


def apply_model(trees, cfg, species, species_dir, model_name, name, input_files):
    """Score every candidate of `trees` with the exported model; write and return the applied Parquet path."""
    species_dir = Path(species_dir)
    manifest = read_manifest(species_dir)
    model_dir = species_dir / "models" / model_name
    sessions, export_meta = load_onnx_models(model_dir, cfg["export"]["onnx_dir_name"], manifest)
    features = manifest["features"]
    df = read_candidates(trees, cfg, species, cfg["input"]["step_size"])
    # Same preselection as the training samples: the model never saw the vetoed candidates.
    veto = manifest.get("competing_mass_veto")
    df = df[passes_veto(df, veto)].reset_index(drop=True)
    df = assign_pt_bins(df, manifest["pt_bins"])  # candidates outside the bins are not scored by O2 either
    df = score_candidates(df, sessions, features).drop(columns=["label"])
    overlap = training_overlap(manifest, input_files)
    if overlap:
        split = cfg["split"]
        df = mark_training_candidates(df, manifest, split["test_size"], split["n_folds"], split["random_state"])

    meta = {
        "model": model_name,
        "case": cfg["case"],
        "species": species,
        "sample_hash": manifest["sample_hash"],
        "features": features,
        "pt_bins": manifest["pt_bins"],
        "onnx_sha256": [b["sha256"] for b in export_meta["bins"]],
        "input_files": [str(f) for f in input_files],
        "training_overlap": overlap,
        "test_size": cfg["split"]["test_size"],
        "n_folds": cfg["split"]["n_folds"],
        "random_state": cfg["split"]["random_state"],
        # Share of the whole file marked in_validation (None: no validation part, see mark_training_candidates).
        "validation_fraction": (1 - cfg["split"]["test_size"]) / cfg["split"]["n_folds"]
        if overlap and manifest.get("bkg_fraction", 1.0) >= 1 else None,
        "competing_mass_veto": veto,
    }
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), APPLIED_META_KEY: json.dumps(meta)})
    out = applied_path(species_dir, model_name, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return out, df
