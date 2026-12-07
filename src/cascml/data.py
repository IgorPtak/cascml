"""Reading O2camlcandidates from AO2D files and preparing training samples."""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import uproot
from sklearn.model_selection import StratifiedKFold, train_test_split

# Key under which cascml stores its metadata in the Parquet schema.
PARQUET_META_KEY = b"cascml"
# Bump when the sample columns or metadata change; read_sample rejects other versions.
# 1: initial format, 2: cand_id column, 3: meta_columns, 4: bkg_fraction applies to the training part only,
# 5: source column (background from real-data sidebands).
FORMAT_VERSION = 5
SAMPLE_COLUMNS_EXTRA = ("pt", "charge", "label", "is_test", "fold", "cand_id", "source")

# `source` column: where a candidate comes from.
SOURCE_MC = 0
SOURCE_DATA = 1
# Background source of the `classes` config: MC background or real-data mass sidebands.
BKG_SOURCES = ("mc", "data_sidebands")
# Added to the entry number of real-data candidates, so that their cand_id never equals an MC cand_id
# (2**48 entries is far more than any input). The same rule is used by cascml apply.
DATA_ID_OFFSET = 1 << 48


class DataError(Exception):
    """Raised when input data cannot be found or does not match the config."""


BASE_COLUMNS = ("fPt", "fCharge", "fMassWindows")


def resolve_inputs(patterns, base_dir):
    """Expand file paths/globs into a sorted list of existing files.

    Relative patterns are resolved against `base_dir`.
    """
    files = []
    for pattern in patterns:
        path = Path(pattern).expanduser()
        if not path.is_absolute():
            path = Path(base_dir) / path
        matches = sorted(glob.glob(str(path)))
        if not matches:
            raise DataError(f"no input files match '{pattern}' (resolved to {path})")
        files.extend(Path(m).resolve() for m in matches)
    return files


def list_trees(files, df_prefix, tree):
    """Return uproot paths 'file:DF_xxx/tree' for every DF directory in `files`."""
    paths = []
    for file in files:
        with uproot.open(file) as f:
            dirs = [k for k in f.keys(recursive=False, cycle=False) if k.startswith(df_prefix)]
            if not dirs:
                raise DataError(f"{file}: no directories starting with '{df_prefix}'")
            for d in dirs:
                if f"{d}/{tree}" not in f:
                    raise DataError(f"{file}: directory '{d}' has no tree '{tree}'")
                paths.append(f"{file}:{d}/{tree}")
    return paths


def candidate_columns(cfg):
    """Tree columns of every candidate: features, meta columns, pt, charge, mass windows (no MC flags)."""
    columns = [spec["column"] for spec in cfg["features"].values()]
    columns += [spec["column"] for spec in cfg["meta_columns"].values()]
    return columns + list(BASE_COLUMNS)


def required_columns(cfg, species):
    """Tree columns needed to build the MC sample for `species`."""
    sp = cfg["species"][species]
    return candidate_columns(cfg) + [sp["signal_flags"]["minus"], sp["signal_flags"]["plus"]]


def bkg_source(cfg):
    """Background source from the classes config: 'mc' or 'data_sidebands'."""
    return cfg["classes"][0]["source"]


def check_columns(tree_path, columns):
    """Raise DataError if any of `columns` is missing in the tree."""
    with uproot.open(tree_path) as t:
        missing = [c for c in columns if c not in t.keys()]
    if missing:
        raise DataError(f"{tree_path}: missing columns {missing}")


def in_mass_window(chunk, sp):
    """Candidates the tree creator flagged as inside the species mass window (bit of fMassWindows)."""
    return (chunk["fMassWindows"] & (1 << sp["mass_window_bit"])) != 0


def select_species(chunk, sp):
    """Keep candidates in the species mass window and add a 0/1 label."""
    chunk = chunk[in_mass_window(chunk, sp)]
    label = chunk[sp["signal_flags"]["minus"]] | chunk[sp["signal_flags"]["plus"]]
    return chunk.assign(label=label.astype("int8"))


def in_sidebands(mass, sidebands):
    """Candidates with dm_min < |mass - pdg_mass| < dm_max (both sides of the peak)."""
    dm = np.abs(np.asarray(mass, dtype=np.float64) - sidebands["pdg_mass"])
    return (dm > sidebands["dm_min"]) & (dm < sidebands["dm_max"])


def passes_veto(frame, veto):
    """Mask of candidates kept by the competing-mass veto: |frame[mass_column] - pdg_mass| >= half_width.

    `veto` is the species' competing_mass_veto config (or None: every candidate is kept). It removes
    reflections, e.g. true Xi -> Lambda pi that also form an Omega candidate when the pion gets the kaon mass.
    """
    if veto is None:
        return np.ones(len(frame), dtype=bool)
    dm = np.abs(frame[veto["mass_column"]].to_numpy(dtype=np.float64) - veto["pdg_mass"])
    return dm >= veto["half_width"]


def iterate_candidates(trees, columns, step_size, id_offset=0):
    """Read `trees` chunk by chunk; every chunk gets cand_id = id_offset + global entry number.

    The entry number counts over all input trees and is assigned before any selection, so it does not
    depend on the chunk size or on the selection.
    """
    for chunk, report in uproot.iterate(trees, columns, step_size=step_size, library="pd", report=True):
        ids = np.arange(report.global_entry_start, report.global_entry_stop, dtype=np.int64) + id_offset
        yield chunk.assign(cand_id=ids)


def to_model_frame(chunk, features, meta_columns=None):
    """Build the sample frame: O2 feature names in config order (float32), meta columns (float32, never
    model inputs), then pt, charge, label, cand_id."""
    out = {}
    for name, spec in features.items():
        values = chunk[spec["column"]].to_numpy(dtype=np.float32)
        if spec.get("transform") == "cos":
            values = np.cos(values)
        out[name] = values
    for name, spec in (meta_columns or {}).items():
        out[name] = chunk[spec["column"]].to_numpy(dtype=np.float32)
    out["pt"] = chunk["fPt"].to_numpy(dtype=np.float32)
    out["charge"] = chunk["fCharge"].to_numpy(dtype=np.int8)
    out["label"] = chunk["label"].to_numpy()
    out["cand_id"] = chunk["cand_id"].to_numpy()
    return pd.DataFrame(out)


# splitmix64 constants (Steele, Lea, Flood 2014).
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


def uniform_from_id(cand_id, seed):
    """Deterministic pseudo-random number in [0, 1) for every cand_id (splitmix64 hash).

    Depends only on (cand_id, seed), not on how the data are split into chunks.
    """
    with np.errstate(over="ignore"):  # uint64 multiplication wraps around on purpose
        z = np.asarray(cand_id, dtype=np.uint64) + np.uint64(seed + 1) * _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / 2.0**53


def is_background_test(cand_id, test_size, seed):
    """Test-set membership of a background candidate, from its cand_id alone.

    Known while the input is still read chunk by chunk, so the test background can be kept whole
    while the training background is downsampled. Uses seed + 1, independent of the downsampling hash.
    """
    return uniform_from_id(cand_id, seed + 1) < test_size


def downsample_background(frame, fraction, test_size, seed):
    """Keep all signal, all test background and the training background with uniform_from_id < fraction."""
    if fraction >= 1:
        return frame
    ids = frame["cand_id"]
    keep = (
        (frame["label"] == 1)
        | is_background_test(ids, test_size, seed)
        | (uniform_from_id(ids, seed) < fraction)
    )
    return frame[keep].reset_index(drop=True)


def load_species(trees, cfg, species, data_trees=None):
    """Read all trees chunk by chunk and return the model frame for `species`.

    Background source 'mc': signal and background from the MC trees. Source 'data_sidebands': only the
    signal is taken from MC; the background is every real-data candidate (`data_trees`) in the mass
    sidebands of the species, with cand_id shifted by DATA_ID_OFFSET. Candidates inside the species'
    competing_mass_veto (if any) are dropped from both.
    """
    sp = cfg["species"][species]
    split = cfg["split"]
    step_size = cfg["input"]["step_size"]
    from_data = bkg_source(cfg) == "data_sidebands"
    veto = sp.get("competing_mass_veto")

    def finish(frame, source):
        # The veto is part of the preselection: applied to signal and background alike, and again in apply.
        frame = frame[passes_veto(frame, veto)]
        frame = frame.assign(source=np.int8(source))
        return downsample_background(frame, sp.get("bkg_fraction", 1.0), split["test_size"], split["random_state"])

    columns = required_columns(cfg, species)
    check_columns(trees[0], columns)
    frames = []
    for chunk in iterate_candidates(trees, columns, step_size):
        frame = to_model_frame(select_species(chunk, sp), cfg["features"], cfg["meta_columns"])
        if from_data:
            frame = frame[frame["label"] == 1]  # MC background is not used
        frames.append(finish(frame, SOURCE_MC))

    if from_data:
        if not data_trees:
            raise DataError("background source 'data_sidebands' needs real-data input files (input.data_files)")
        sidebands = sp["sidebands"]
        columns = candidate_columns(cfg)
        check_columns(data_trees[0], columns)
        for chunk in iterate_candidates(data_trees, columns, step_size, id_offset=DATA_ID_OFFSET):
            chunk = chunk[in_mass_window(chunk, sp)].assign(label=np.int8(0))
            frame = to_model_frame(chunk, cfg["features"], cfg["meta_columns"])
            frames.append(finish(frame[in_sidebands(frame[sidebands["mass_column"]], sidebands)], SOURCE_DATA))
    return pd.concat(frames, ignore_index=True)


def assign_pt_bins(df, edges):
    """Add `pt_bin` (index into `edges`) and drop candidates outside [edges[0], edges[-1])."""
    edges = np.asarray(edges, dtype=np.float32)
    idx = np.searchsorted(edges, df["pt"].to_numpy(), side="right") - 1
    inside = (idx >= 0) & (idx < len(edges) - 1)
    return df[inside].assign(pt_bin=idx[inside].astype(np.int8)).reset_index(drop=True)


def split_train_test(df, test_size, n_folds, random_state):
    """Add `is_test` and `fold` separately in every pT bin.

    Signal is split into train/test with an exact stratified split. Background test membership comes from
    is_background_test (a hash of cand_id), the same rule downsample_background uses to keep the test
    background whole; with many background candidates its test share is test_size up to binomial
    fluctuations. Test candidates get fold -1; the training part is split into stratified folds
    0..n_folds-1 for validation / cross-validation.
    """
    # Series aligned on df.index, so the result does not depend on how the rows are numbered.
    is_test = pd.Series(False, index=df.index)
    fold = pd.Series(-1, index=df.index, dtype=np.int8)
    for b, group in df.groupby("pt_bin"):
        counts = group["label"].value_counts()
        if len(counts) < 2:
            raise DataError(f"pT bin {b}: need both signal and background to split, got {counts.to_dict()}")
        signal = (group["label"] == 1).to_numpy()
        bkg_idx = group.index[~signal]
        bkg_test = is_background_test(group["cand_id"].to_numpy()[~signal], test_size, random_state)
        try:
            sig_train, sig_test = train_test_split(group.index[signal], test_size=test_size, random_state=random_state)
            # union() sorts, so the fold split below sees the rows in index order.
            train_idx = pd.Index(sig_train).union(bkg_idx[~bkg_test])
            test_idx = pd.Index(sig_test).union(bkg_idx[bkg_test])
            labels = group.loc[train_idx, "label"]
            if labels.value_counts().min() < n_folds:
                # scikit-learn only warns here and would produce folds without signal.
                raise ValueError(f"training part has {labels.value_counts().to_dict()}, fewer than {n_folds} per class")
            folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
            for k, (_, val_pos) in enumerate(folds.split(train_idx, labels)):
                fold[train_idx[val_pos]] = k
        except ValueError as err:
            raise DataError(f"pT bin {b}: too few candidates to split ({counts.to_dict()}): {err}") from err
        is_test[test_idx] = True
    return df.assign(is_test=is_test, fold=fold)


def check_guards(df, edges, guards, species):
    """Raise DataError if any pT bin is empty or has too little signal in train or test."""
    for b in range(len(edges) - 1):
        group = df[df["pt_bin"] == b]
        signal = group["label"] == 1
        n_train = int((signal & ~group["is_test"]).sum())
        n_test = int((signal & group["is_test"]).sum())
        if n_train < guards["min_signal_train"] or n_test < guards["min_signal_test"]:
            raise DataError(
                f"{species} pT [{edges[b]}, {edges[b + 1]}): signal train={n_train}, test={n_test}; "
                f"need >= {guards['min_signal_train']} / {guards['min_signal_test']}"
            )


def prepare_species(trees, cfg, species, data_trees=None):
    """Full sample for `species`: selection, O2 features, pT bins, train/test/fold split, statistics guards."""
    edges = cfg["species"][species]["pt_bins"]
    split = cfg["split"]
    df = assign_pt_bins(load_species(trees, cfg, species, data_trees), edges)
    df = split_train_test(df, split["test_size"], split["n_folds"], split["random_state"])
    check_guards(df, edges, cfg["guards"], species)
    return df


# Config keys that do not change the samples; left out of sample_hash so that editing them does not
# invalidate samples already on disk. sign_symmetry acts only in training, significance only after it.
NOT_IN_SAMPLE_HASH = ("model_params", "sign_symmetry", "significance")


def sample_hash(cfg, input_files, data_files=()):
    """Short fingerprint of everything that determines the samples: analysis config, MC and data input files."""
    cfg = {k: v for k, v in cfg.items() if k not in NOT_IN_SAMPLE_HASH}
    inputs = {"inputs": [str(f) for f in input_files], "data_inputs": [str(f) for f in data_files]}
    payload = json.dumps({"config": cfg, **inputs}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def bin_dir_name(lo, hi):
    return f"pt_{lo:g}_{hi:g}"


def write_samples(df, cfg, species, input_files, output_root, data_files=()):
    """Write one Parquet file per pT bin and a manifest.json; return the manifest path.

    `input_files` are the MC files, `data_files` the real-data files of the sideband background (if any).
    """
    edges = cfg["species"][species]["pt_bins"]
    features = list(cfg["features"])
    meta_columns = list(cfg["meta_columns"])
    species_dir = Path(output_root) / cfg["case"] / species
    fingerprint = sample_hash(cfg, input_files, data_files)
    bins = []
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        rel_path = Path(bin_dir_name(lo, hi)) / "data" / "sample.parquet"
        meta = {
            "format_version": FORMAT_VERSION,
            "case": cfg["case"],
            "species": species,
            "pt_lo": lo,
            "pt_hi": hi,
            "features": features,
            "meta_columns": meta_columns,
            "sample_hash": fingerprint,
            "input_files": [str(f) for f in input_files],
            "data_input_files": [str(f) for f in data_files],
        }
        part = df.loc[df["pt_bin"] == b, features + meta_columns + list(SAMPLE_COLUMNS_EXTRA)]
        table = pa.Table.from_pandas(part, preserve_index=False)
        table = table.replace_schema_metadata({**table.schema.metadata, PARQUET_META_KEY: json.dumps(meta)})
        (species_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, species_dir / rel_path)
        bins.append({"pt_lo": lo, "pt_hi": hi, "file": str(rel_path), **_counts(part)})
    manifest = {
        "format_version": FORMAT_VERSION,
        "case": cfg["case"],
        "species": species,
        "sample_hash": fingerprint,
        "features": features,
        "meta_columns": meta_columns,
        "pt_bins": edges,
        "bins": bins,
        "bkg_fraction": cfg["species"][species].get("bkg_fraction", 1.0),
        "bkg_source": bkg_source(cfg),
        "data_input_files": [str(f) for f in data_files],
        # Preselection the analysis must repeat before applying the score thresholds (None: no veto).
        "competing_mass_veto": cfg["species"][species].get("competing_mass_veto"),
    }
    manifest_path = species_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def _counts(part):
    signal = part["label"] == 1
    return {
        "n_train_signal": int((signal & ~part["is_test"]).sum()),
        "n_train_bkg": int((~signal & ~part["is_test"]).sum()),
        "n_test_signal": int((signal & part["is_test"]).sum()),
        "n_test_bkg": int((~signal & part["is_test"]).sum()),
        "n_signal_per_fold": [int((signal & (part["fold"] == k)).sum()) for k in sorted(part["fold"].unique()) if k >= 0],
    }


def read_sample(path, expected_hash=None):
    """Read one Parquet sample; return (DataFrame, metadata). Raise DataError if it is stale."""
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[PARQUET_META_KEY])
    version = meta.get("format_version", 1)
    if version != FORMAT_VERSION:
        raise DataError(
            f"{path}: sample format version {version}, this cascml expects {FORMAT_VERSION}; "
            "regenerate it with cascml"
        )
    if expected_hash is not None and meta["sample_hash"] != expected_hash:
        raise DataError(
            f"{path}: sample was produced with a different config or inputs "
            f"(hash {meta['sample_hash']}, expected {expected_hash}); regenerate it with cascml"
        )
    return table.to_pandas(), meta


def read_manifest(species_dir):
    """Read manifest.json of one species; file paths in the result are absolute."""
    species_dir = Path(species_dir)
    manifest = json.loads((species_dir / "manifest.json").read_text())
    for entry in manifest["bins"]:
        entry["file"] = species_dir / entry["file"]
    return manifest
