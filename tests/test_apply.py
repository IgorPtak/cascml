import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import xgboost as xgb
import yaml

from cascml.apply import APPLIED_META_KEY, apply_model, applied_path, training_overlap
from cascml.cli import main
from cascml.data import (
    DATA_ID_OFFSET,
    SOURCE_DATA,
    DataError,
    event_fold,
    bin_dir_name,
    list_trees,
    read_manifest,
    write_samples,
)
from cascml.export import ExportError, export_species
from cascml.train import feature_matrix, train_species

PARAMS = {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.3, "eval_metric": "auc", "n_jobs": 1}
FLAGS = ("fIsXiMinus", "fIsXiPlus", "fIsOmegaMinus", "fIsOmegaPlus")


@pytest.fixture
def exported(cfg, tmp_path, make_sample):
    """Species dir with model 'm' trained and exported to ONNX."""
    df = make_sample(cfg, signal_shift=1.0)
    sdir = write_samples(df, cfg, "xi", [Path("/data/fake.root")], tmp_path).parent
    train_species(sdir, PARAMS, "m", seed=42)
    export_species(sdir, "m", cfg["export"]["onnx_dir_name"], opset=15, seed=0)
    return sdir


@pytest.fixture
def data_file(make_ao2d):
    """Real-data-like AO2D: no MC flag columns; varied features; two candidates outside the Xi window or bins."""
    rng = np.random.default_rng(1)
    rows = [
        {
            "fCascRadius": rng.uniform(0.5, 20), "fV0radius": rng.uniform(1, 30),
            "fCascPA": rng.uniform(0, 0.2), "fV0PA": rng.uniform(0, 0.2),
            "fDCAbachtopv": rng.normal(), "fBachBaryonDCAxyToPV": 1000.0 if i % 7 == 0 else rng.normal(),
            "fPt": rng.uniform(0.6, 9.0), "fCharge": int(rng.choice([-1, 1])),
            "fCentrality": float(i // 3),  # collisions of 3 consecutive candidates
        }
        for i in range(60)
    ]
    rows.append({"fPt": 2.0, "fMassWindows": 2})  # Omega window only: not an Xi candidate
    rows.append({"fPt": 0.1})  # below the first pT bin: not scored (as in O2)
    return make_ao2d([rows[:30], rows[30:]], drop=FLAGS)


def test_apply_scores_every_candidate_like_the_trained_model(exported, data_file, cfg):
    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    out, df = apply_model(trees, cfg, "xi", exported, "m", "data", [data_file])

    assert out == applied_path(exported, "m", "data")
    assert len(df) == 60  # the two candidates outside the window / bins are dropped
    assert df["cand_id"].tolist() == [DATA_ID_OFFSET + i for i in range(60)]  # same rule as data in prepare
    assert df["score"].between(0, 1).all()
    assert "label" not in df.columns

    manifest = read_manifest(exported)
    for b, entry in enumerate(manifest["bins"]):
        rows = df[df["pt_bin"] == b]
        clf = xgb.XGBClassifier()
        clf.load_model(exported / "models" / "m" / bin_dir_name(entry["pt_lo"], entry["pt_hi"]) / "model.ubj")
        expected = clf.predict_proba(feature_matrix(rows, manifest["features"]))[:, 1]
        assert np.max(np.abs(rows["score"].to_numpy() - expected), initial=0.0) <= 1e-5

    meta = json.loads(pq.read_schema(out).metadata[APPLIED_META_KEY])
    assert meta["model"] == "m"
    assert meta["sample_hash"] == manifest["sample_hash"]
    assert meta["input_files"] == [{"name": data_file.name, "size": data_file.stat().st_size}]
    assert meta["training_overlap"] is False
    assert "in_training" not in df.columns  # files not used in training: every candidate is independent


def test_apply_uses_cos_of_angles(exported, data_file, cfg):
    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    _, df = apply_model(trees, cfg, "xi", exported, "m", "data", [data_file])
    assert df["casccosPA"].min() > 0.97  # angles up to 0.2 rad, so cos >= 0.98


def test_apply_needs_export(cfg, tmp_path, make_sample, data_file):
    sdir = write_samples(make_sample(cfg, signal_shift=1.0), cfg, "xi", [Path("/data/fake.root")], tmp_path).parent
    train_species(sdir, PARAMS, "m", seed=42)
    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    with pytest.raises(ExportError, match="run cascml export"):
        apply_model(trees, cfg, "xi", sdir, "m", "data", [data_file])


def test_apply_rejects_changed_onnx_file(exported, data_file, cfg):
    onnx = next((exported / "models" / "m" / "onnx").glob("*.onnx"))
    onnx.write_bytes(onnx.read_bytes() + b"\0")
    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    with pytest.raises(ExportError, match="sha256"):
        apply_model(trees, cfg, "xi", exported, "m", "data", [data_file])


def test_main_apply(exported, data_file, cfg, tmp_path, capsys):
    config = tmp_path / "analysis.yml"
    config.write_text(yaml.safe_dump(cfg))
    argv = ["apply", "-c", str(config), "--output", str(tmp_path), "--model", "m", "--input", str(data_file)]
    assert main(argv) == 0
    assert "candidates scored" in capsys.readouterr().out
    assert applied_path(exported, "m", "AO2D").is_file()  # default name: input file stem


def _sample_with_data_background(cfg, make_sample, tmp_path, data_file, fold_rule=event_fold):
    """Sample whose background in bin 0 is the first 40 data candidates (collisions of 3 entries, as in
    data_file), split by `fold_rule` of their event_id; trained and exported as model 'm'."""
    split = cfg["split"]
    df = make_sample(cfg, signal_shift=1.0)
    rows = df.index[(df["pt_bin"] == 0) & (df["label"] == 0)][:40]
    ids = DATA_ID_OFFSET + np.arange(40, dtype=np.int64)
    events = DATA_ID_OFFSET + np.arange(40, dtype=np.int64) // 3 * 3
    fold = fold_rule(events, split["test_size"], split["n_folds"], split["random_state"])
    df.loc[rows, "cand_id"] = ids
    df.loc[rows, "event_id"] = events
    df.loc[rows, "source"] = np.int8(SOURCE_DATA)
    df.loc[rows, "fold"] = fold
    df.loc[rows, "is_test"] = fold == -1
    sdir = write_samples(df, cfg, "xi", [Path("/data/mc.root")], tmp_path, data_files=[data_file]).parent
    train_species(sdir, PARAMS, "m", seed=42)
    export_species(sdir, "m", cfg["export"]["onnx_dir_name"], opset=15, seed=0)
    return sdir, ids, fold


def test_apply_marks_candidates_used_in_training(cfg, tmp_path, make_sample, data_file):
    cfg["split"]["event_column"] = "fCentrality"
    test_size, n_folds, seed = cfg["split"]["test_size"], cfg["split"]["n_folds"], cfg["split"]["random_state"]
    sdir, ids, fold = _sample_with_data_background(cfg, make_sample, tmp_path, data_file)

    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    out, applied = apply_model(trees, cfg, "xi", sdir, "m", "data", [data_file])
    # Collisions of 3 consecutive entries (centrality i // 3 in data_file).
    entry = applied["cand_id"] - DATA_ID_OFFSET
    assert (applied.loc[entry < 60, "event_id"] == DATA_ID_OFFSET + entry[entry < 60] // 3 * 3).all()
    # Only data candidates of the training folds (>= 1) of the sample are marked as trained on.
    used = set(ids[fold > 0])
    assert applied["in_training"].tolist() == [c in used for c in applied["cand_id"]]
    # Test and validation parts: the event hash, for every candidate, also outside the sample.
    expected = event_fold(applied["event_id"], test_size, n_folds, seed)
    assert applied["test_part"].tolist() == (expected == -1).tolist()
    assert applied["in_validation"].tolist() == (expected == 0).tolist()
    assert (applied.groupby("event_id")["test_part"].nunique() == 1).all()
    assert not (applied["in_training"] & (applied["in_validation"] | applied["test_part"])).any()
    meta = json.loads(pq.read_schema(out).metadata[APPLIED_META_KEY])
    assert meta["training_overlap"] is True
    assert meta["validation_fraction"] == pytest.approx((1 - test_size) / n_folds)
    assert meta["event_column"] == "fCentrality"


def test_apply_rejects_samples_split_by_another_rule(cfg, tmp_path, make_sample, data_file):
    cfg["split"]["event_column"] = "fCentrality"

    def shifted(events, test_size, n_folds, seed):  # e.g. samples made with another random_state
        return event_fold(events, test_size, n_folds, seed + 1)

    sdir, _, _ = _sample_with_data_background(cfg, make_sample, tmp_path, data_file, fold_rule=shifted)
    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    with pytest.raises(DataError, match="samples and apply disagree"):
        apply_model(trees, cfg, "xi", sdir, "m", "data", [data_file])


def test_apply_rejects_other_collision_numbering(cfg, tmp_path, make_sample, data_file):
    # Samples made with event_column, apply run without it: each candidate would be its own collision.
    cfg["split"]["event_column"] = "fCentrality"
    sdir, _, _ = _sample_with_data_background(cfg, make_sample, tmp_path, data_file)
    del cfg["split"]["event_column"]
    trees = list_trees([data_file], "DF_", "O2camlcandidates")
    with pytest.raises(DataError, match="event_id"):
        apply_model(trees, cfg, "xi", sdir, "m", "data", [data_file])


def test_apply_uses_the_preselection_of_the_samples(cfg, tmp_path, make_sample, make_ao2d):
    cuts = [{"column": "fBachTPCRows", "min": 50}]
    cfg["species"]["xi"]["preselection"] = cuts
    sdir = write_samples(make_sample(cfg, signal_shift=1.0), cfg, "xi", [Path("/data/fake.root")], tmp_path).parent
    train_species(sdir, PARAMS, "m", seed=42)
    export_species(sdir, "m", cfg["export"]["onnx_dir_name"], opset=15, seed=0)
    data = make_ao2d([[{"fBachTPCRows": 0.0}, {}]], drop=FLAGS)  # entry 0 fails the preselection
    del cfg["species"]["xi"]["preselection"]  # apply follows the samples, not the current config
    out, df = apply_model(list_trees([data], "DF_", "O2camlcandidates"), cfg, "xi", sdir, "m", "data", [data])
    assert list(df["cand_id"]) == [DATA_ID_OFFSET + 1]
    assert json.loads(pq.read_schema(out).metadata[APPLIED_META_KEY])["preselection"] == cuts


def test_training_overlap_needs_the_same_file_list():
    # Files are compared by name and size, so the same files in another directory still match.
    manifest = {"data_input_files": [{"name": "a.root", "size": None}, {"name": "b.root", "size": None}]}
    assert training_overlap(manifest, [Path("/d/a.root"), Path("/d/b.root")]) is True
    assert training_overlap(manifest, [Path("/elsewhere/a.root"), Path("/elsewhere/b.root")]) is True
    assert training_overlap(manifest, [Path("/d/c.root")]) is False
    for files in ([Path("/d/a.root")], [Path("/d/b.root"), Path("/d/a.root")]):
        with pytest.raises(DataError, match="exactly"):
            training_overlap(manifest, files)


def test_apply_uses_the_competing_mass_veto_of_the_samples(cfg, tmp_path, make_sample, make_ao2d):
    veto = {"mass_column": "mass_omega", "pdg_mass": 1.67245, "half_width": 0.008}
    cfg["species"]["xi"]["competing_mass_veto"] = veto
    sdir = write_samples(make_sample(cfg, signal_shift=1.0), cfg, "xi", [Path("/data/fake.root")], tmp_path).parent
    train_species(sdir, PARAMS, "m", seed=42)
    export_species(sdir, "m", cfg["export"]["onnx_dir_name"], opset=15, seed=0)
    # Entry 0 has m_Omega at the PDG mass (vetoed), entry 1 is far from it.
    data = make_ao2d([[{"fMOmega": 1.6725}, {"fMOmega": 1.70}]], drop=FLAGS)
    del cfg["species"]["xi"]["competing_mass_veto"]  # apply follows the samples, not the current config
    out, df = apply_model(list_trees([data], "DF_", "O2camlcandidates"), cfg, "xi", sdir, "m", "data", [data])
    assert list(df["cand_id"]) == [DATA_ID_OFFSET + 1]
    assert json.loads(pq.read_schema(out).metadata[APPLIED_META_KEY])["competing_mass_veto"] == veto
