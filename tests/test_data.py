import numpy as np
import pandas as pd
import pytest
import uproot
import yaml

from conftest import TREE_DEFAULTS
from cascml.cli import main
from cascml.data import (
    DATA_ID_OFFSET,
    SOURCE_DATA,
    SOURCE_MC,
    FORMAT_VERSION,
    DataError,
    assign_pt_bins,
    check_guards,
    event_fold,
    downsample_background,
    passes_preselection,
    event_ids,
    is_background_test,
    list_trees,
    load_species,
    prepare_species,
    read_manifest,
    read_sample,
    required_columns,
    resolve_inputs,
    sample_hash,
    select_species,
    split_train_test,
    to_model_frame,
    uniform_from_id,
    write_samples,
)


def test_relative_path_resolved_against_base_dir(tmp_path):
    (tmp_path / "a.root").touch()
    assert resolve_inputs(["a.root"], tmp_path) == [(tmp_path / "a.root").resolve()]


def test_glob_is_expanded_and_sorted(tmp_path):
    (tmp_path / "b.root").touch()
    (tmp_path / "a.root").touch()
    assert resolve_inputs(["*.root"], tmp_path) == [
        (tmp_path / "a.root").resolve(),
        (tmp_path / "b.root").resolve(),
    ]


def test_absolute_path_ignores_base_dir(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.root").touch()
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    assert resolve_inputs([str(data_dir / "a.root")], other_dir) == [(data_dir / "a.root").resolve()]


def test_result_has_no_parent_references(tmp_path):
    sub = tmp_path / "configs"
    sub.mkdir()
    (tmp_path / "a.root").touch()
    [path] = resolve_inputs(["../a.root"], sub)
    assert ".." not in path.parts


def test_missing_input_raises(tmp_path):
    with pytest.raises(DataError, match="no input files"):
        resolve_inputs(["nie_ma_*.root"], tmp_path)


@pytest.fixture
def fake_ao2d(tmp_path):
    path = tmp_path / "AO2D.root"
    with uproot.recreate(path) as f:
        f["DF_1/O2camlcandidates"] = {"fPt": np.array([1.0, 2.0], dtype=np.float32)}
        f["DF_2/O2camlcandidates"] = {"fPt": np.array([3.0], dtype=np.float32)}
        f["parentFiles"] = "not a DF"
    return path


def test_list_trees_finds_dfs_and_skips_other_keys(fake_ao2d):
    assert list_trees([fake_ao2d], "DF_", "O2camlcandidates") == [
        f"{fake_ao2d}:DF_1/O2camlcandidates",
        f"{fake_ao2d}:DF_2/O2camlcandidates",
    ]


def test_list_trees_raises_without_df_dirs(fake_ao2d):
    with pytest.raises(DataError, match="no directories starting with 'XX_'"):
        list_trees([fake_ao2d], "XX_", "O2camlcandidates")


def test_list_trees_raises_without_tree(fake_ao2d):
    with pytest.raises(DataError, match="no tree 'O2nope'"):
        list_trees([fake_ao2d], "DF_", "O2nope")


def test_list_trees_output_is_readable_by_uproot(fake_ao2d):
    # Contract with the next step: the paths must be accepted by uproot.iterate.
    paths = list_trees([fake_ao2d], "DF_", "O2camlcandidates")
    assert sum(len(chunk["fPt"]) for chunk in uproot.iterate(paths, ["fPt"], library="np")) == 3


def test_hyperloop_file_has_192_dfs(hyperloop_file):
    assert len(list_trees([hyperloop_file], "DF_", "O2camlcandidates")) == 192


XI = {"mass_window_bit": 0, "signal_flags": {"minus": "fIsXiMinus", "plus": "fIsXiPlus"}}
OMEGA = {"mass_window_bit": 1, "signal_flags": {"minus": "fIsOmegaMinus", "plus": "fIsOmegaPlus"}}


@pytest.fixture
def mixed_chunk():
    # One row per case that matters for the species selection.
    return pd.DataFrame(
        {
            "fMassWindows": np.array([1, 3, 2, 1], dtype=np.uint8),
            "fIsXiMinus": [True, False, True, False],
            "fIsXiPlus": [False, True, False, False],
            "fIsOmegaMinus": [False, False, False, False],
            "fIsOmegaPlus": [False, False, False, False],
        },
        index=["xi_only", "both_windows", "omega_only", "xi_bkg"],
    )


def test_select_xi(mixed_chunk):
    out = select_species(mixed_chunk, XI)
    assert list(out.index) == ["xi_only", "both_windows", "xi_bkg"]
    assert list(out["label"]) == [1, 1, 0]


def test_select_omega_keeps_true_xi_as_background(mixed_chunk):
    out = select_species(mixed_chunk, OMEGA)
    assert list(out.index) == ["both_windows", "omega_only"]
    assert list(out["label"]) == [0, 0]


def test_required_columns(cfg):
    columns = required_columns(cfg, "xi")
    assert columns[:12] == [spec["column"] for spec in cfg["features"].values()]
    assert set(columns[12:]) == {
        "fMXi", "fMOmega", "fCentrality", "fPt", "fCharge", "fMassWindows", "fIsXiMinus", "fIsXiPlus"
    }


def test_model_frame_columns_and_types(cfg):
    chunk = pd.DataFrame({col: [default] for col, (_, default) in TREE_DEFAULTS.items()}).assign(label=1, cand_id=0, event_id=0)
    out = to_model_frame(chunk, cfg["features"], cfg["meta_columns"])
    meta = list(cfg["meta_columns"])
    assert list(out.columns) == list(cfg["features"]) + meta + ["pt", "charge", "label", "cand_id", "event_id"]
    assert all(out[name].dtype == np.float32 for name in list(cfg["features"]) + meta)
    assert out["centrality"][0] == np.float32(50.0)


def test_model_frame_applies_cos(cfg):
    angles = np.array([0.0, 0.1, 0.45], dtype=np.float32)
    chunk = pd.DataFrame({col: [default] * 3 for col, (_, default) in TREE_DEFAULTS.items()}).assign(label=0, cand_id=[0, 1, 2], event_id=0)
    chunk["fCascPA"] = angles
    out = to_model_frame(chunk, cfg["features"])
    assert out["casccosPA"][0] == 1.0
    assert np.isclose(out["casccosPA"], np.cos(angles.astype(np.float64)), atol=1e-6).all()
    assert (out["cascradius"] == np.float32(2.0)).all()
    assert list(out["cand_id"]) == [0, 1, 2]


def test_load_species_reads_all_dfs(make_ao2d, cfg):
    path = make_ao2d(
        [
            [{"fMassWindows": 1, "fIsXiMinus": True}, {"fMassWindows": 2}],
            [{"fMassWindows": 3, "fIsXiPlus": True, "fCharge": 1}, {"fMassWindows": 1}],
        ]
    )
    out = load_species(list_trees([path], "DF_", "O2camlcandidates"), cfg, "xi")
    assert list(out["label"]) == [1, 1, 0]
    assert list(out["charge"]) == [-1, 1, -1]
    assert list(out.index) == [0, 1, 2]
    # Entry 1 (Omega window only) is dropped: cand_id keeps the global entry number, the index does not.
    assert list(out["cand_id"]) == [0, 2, 3]


def test_load_species_takes_background_from_data_sidebands(make_ao2d, sideband_cfg):
    cfg = sideband_cfg
    # MC: signal is kept, MC background (entry 1) is not used.
    mc = make_ao2d([[{"fIsXiMinus": True}, {"fMXi": 1.35}, {"fIsXiPlus": True, "fCharge": 1}]], name="mc.root")
    # Data, |m - 1.32171|: 0 (peak), 0.030, 0.030 (sidebands), 0.050 (outside), 0.028 but Omega window only.
    data = make_ao2d(
        [[{"fMXi": 1.32171}, {"fMXi": 1.35171}, {"fMXi": 1.29171}],
         [{"fMXi": 1.37171}, {"fMXi": 1.35, "fMassWindows": 2}]],
        drop=("fIsXiMinus", "fIsXiPlus", "fIsOmegaMinus", "fIsOmegaPlus"),  # real data has no MC flags
        name="data.root",
    )
    trees = list_trees([mc], "DF_", "O2camlcandidates")
    data_trees = list_trees([data], "DF_", "O2camlcandidates")
    out = load_species(trees, cfg, "xi", data_trees)
    assert list(out["label"]) == [1, 1, 0, 0]
    assert list(out["source"]) == [SOURCE_MC, SOURCE_MC, SOURCE_DATA, SOURCE_DATA]
    # Data cand_id = offset + entry number in the data files, never equal to an MC cand_id.
    assert list(out["cand_id"]) == [0, 2, DATA_ID_OFFSET + 1, DATA_ID_OFFSET + 2]


def test_passes_preselection_bounds():
    frame = pd.DataFrame({"x": [-6.0, -5.0, 0.0, 5.0, 6.0, np.nan], "y": [10, 49, 50, 51, 200, 60]})
    assert passes_preselection(frame, [{"column": "x", "abs_max": 5}]).tolist() == [False, True, True, True, False, False]
    both = [{"column": "x", "min": -5, "max": 5.5}, {"column": "y", "min": 50}]
    assert passes_preselection(frame, both).tolist() == [False, False, True, True, False, False]
    assert passes_preselection(frame, None).all() and passes_preselection(frame, []).all()


def test_load_species_applies_preselection_to_mc_and_data(make_ao2d, sideband_cfg):
    # TPC rows >= 50 (cut upstream in the real data, not in the MC) and the bachelor pion PID band.
    cfg = sideband_cfg
    cfg["species"]["xi"]["preselection"] = [
        {"column": "fBachTPCRows", "min": 50}, {"column": "fBachTPCSigmaPi", "abs_max": 5},
    ]
    mc = make_ao2d(
        [[{"fIsXiMinus": True, "fBachTPCRows": 0.0},  # ITS-only bachelor: not in the data, dropped
          {"fIsXiMinus": True, "fBachTPCSigmaPi": 6.0},  # outside the PID band: dropped
          {"fIsXiMinus": True}]],
        name="mc.root",
    )
    data = make_ao2d(
        [[{"fMXi": 1.35171, "fBachTPCSigmaPi": -7.0}, {"fMXi": 1.29171}]],
        drop=("fIsXiMinus", "fIsXiPlus", "fIsOmegaMinus", "fIsOmegaPlus"),
        name="data.root",
    )
    out = load_species(
        list_trees([mc], "DF_", "O2camlcandidates"), cfg, "xi", list_trees([data], "DF_", "O2camlcandidates")
    )
    assert list(out["cand_id"]) == [2, DATA_ID_OFFSET + 1]


def test_load_species_applies_competing_mass_veto(make_ao2d, sideband_cfg):
    cfg = sideband_cfg
    cfg["species"]["xi"]["competing_mass_veto"] = {"mass_column": "mass_omega", "pdg_mass": 1.67245, "half_width": 0.008}
    # |m_Omega - 1.67245| = 0.00005 (vetoed), 0.0086 (kept), 0.03 (kept). No point exactly at 0.008:
    # the masses are float32, so the boundary itself is not representable.
    mc = make_ao2d(
        [[{"fIsXiMinus": True, "fMOmega": 1.6725}, {"fIsXiMinus": True, "fMOmega": 1.68105},
          {"fIsXiMinus": True, "fMOmega": 1.70245}]],
        name="mc.root",
    )
    # Data sidebands: the first is vetoed, the second kept.
    data = make_ao2d(
        [[{"fMXi": 1.35171, "fMOmega": 1.6725}, {"fMXi": 1.29171, "fMOmega": 1.64}]],
        drop=("fIsXiMinus", "fIsXiPlus", "fIsOmegaMinus", "fIsOmegaPlus"),
        name="data.root",
    )
    out = load_species(
        list_trees([mc], "DF_", "O2camlcandidates"), cfg, "xi", list_trees([data], "DF_", "O2camlcandidates")
    )
    assert list(out["cand_id"]) == [1, 2, DATA_ID_OFFSET + 1]
    assert list(out["label"]) == [1, 1, 0]


def test_load_species_needs_data_files_for_sideband_background(make_ao2d, sideband_cfg):
    mc = make_ao2d([[{"fIsXiMinus": True}]])
    with pytest.raises(DataError, match="data_files"):
        load_species(list_trees([mc], "DF_", "O2camlcandidates"), sideband_cfg, "xi")


def test_load_species_reports_missing_column(make_ao2d, cfg):
    path = make_ao2d([[{}]], drop=("fCascRadius",))
    with pytest.raises(DataError, match="fCascRadius"):
        load_species(list_trees([path], "DF_", "O2camlcandidates"), cfg, "xi")


def test_hyperloop_xi_sample(hyperloop_file, cfg):
    out = load_species(list_trees([hyperloop_file], "DF_", "O2camlcandidates"), cfg, "xi")
    assert len(out) == 12050
    assert out["label"].sum() == 5450
    assert set(out.loc[out["label"] == 1, "charge"]) == {-1, 1}
    # Tree-creator cut cos(PA) >= 0.9 must survive the angle -> cos transform.
    assert out["casccosPA"].min() >= np.float32(0.9)
    assert out["cand_id"].is_unique
    assert out["cand_id"].min() >= 0 and out["cand_id"].max() <= 14866
    assert out["cand_id"].dtype == np.int64


EDGES = [0.5, 1.5, 3.0, 10.0]


def o2_find_pt_bin(edges, pt):
    # Direct transcription of findPtBin in cascademlselection.cxx (std::upper_bound - 1, -1 outside).
    if pt < edges[0] or pt >= edges[-1]:
        return -1
    return next(i for i, e in enumerate(edges) if e > pt) - 1


def test_pt_bin_edges_are_lower_inclusive():
    df = pd.DataFrame({"pt": np.array([0.49, 0.5, 1.4999, 1.5, 9.99, 10.0], dtype=np.float32)})
    out = assign_pt_bins(df, EDGES)
    assert list(out["pt"]) == list(np.array([0.5, 1.4999, 1.5, 9.99], dtype=np.float32))
    assert list(out["pt_bin"]) == [0, 0, 1, 2]
    assert list(out.index) == [0, 1, 2, 3]


def test_pt_bins_match_o2_find_pt_bin():
    pt = np.random.default_rng(1).uniform(0.0, 12.0, 2000).astype(np.float32)
    out = assign_pt_bins(pd.DataFrame({"pt": pt}), EDGES)
    expected = [b for b in (o2_find_pt_bin(EDGES, p) for p in pt) if b >= 0]
    assert list(out["pt_bin"]) == expected


@pytest.fixture
def binned():
    # Two bins, 30% signal in each.
    rng = np.random.default_rng(2)
    n = 20_000
    return pd.DataFrame(
        {
            "pt_bin": np.repeat([0, 1], n // 2).astype(np.int8),
            "label": (rng.random(n) < 0.3).astype(np.int8),
            "cand_id": np.arange(n, dtype=np.int64),
            # Collisions of 4 consecutive candidates.
            "event_id": np.arange(n, dtype=np.int64) // 4 * 4,
        }
    )


def test_split_is_stratified_per_bin(binned):
    out = split_train_test(binned, 0.3, 5, 42)
    for _, group in out.groupby("pt_bin"):
        signal = group["label"] == 1
        # Hash of event_id: test_size up to fluctuations of ~2500 collisions per bin, for both classes.
        assert abs(group.loc[signal, "is_test"].mean() - 0.3) < 0.04
        assert abs(group.loc[~signal, "is_test"].mean() - 0.3) < 0.04
        sig_frac_train = group.loc[~group["is_test"], "label"].mean()
        sig_frac_test = group.loc[group["is_test"], "label"].mean()
        assert abs(sig_frac_train - sig_frac_test) < 0.03


def test_split_is_the_event_hash(binned):
    out = split_train_test(binned, 0.3, 5, 42)
    assert (out["is_test"].to_numpy() == is_background_test(out["event_id"], 0.3, 42)).all()
    assert (out["fold"].to_numpy() == event_fold(out["event_id"], 0.3, 5, 42)).all()


def test_split_keeps_a_collision_together(binned):
    # Candidates of one collision share V0s and bachelors: never in two folds (test = fold -1),
    # signal and background alike.
    out = split_train_test(binned, 0.3, 5, 42)
    assert (out.groupby("event_id")["fold"].nunique() == 1).all()


def test_folds_cover_training_part_only(binned):
    out = split_train_test(binned, 0.3, 5, 42)
    assert (out.loc[out["is_test"], "fold"] == -1).all()
    assert set(out.loc[~out["is_test"], "fold"]) == {0, 1, 2, 3, 4}


def test_folds_are_balanced(binned):
    out = split_train_test(binned, 0.3, 5, 42)
    for _, group in out[~out["is_test"]].groupby("pt_bin"):
        for _, part in group.groupby("label"):
            share = part["fold"].value_counts(normalize=True)
            assert share.max() - share.min() < 0.07  # collisions: up to fluctuations


def test_split_is_reproducible(binned):
    a = split_train_test(binned, 0.3, 5, 42)
    b = split_train_test(binned, 0.3, 5, 42)
    assert (a["is_test"] == b["is_test"]).all() and (a["fold"] == b["fold"]).all()


def test_split_does_not_depend_on_row_numbering(binned):
    # Same rows with a non-contiguous index must get the same split, row by row.
    shifted = binned.set_index(binned.index * 3 + 7)
    a = split_train_test(binned, 0.3, 5, 42)
    b = split_train_test(shifted, 0.3, 5, 42)
    assert (a["is_test"].to_numpy() == b["is_test"].to_numpy()).all()
    assert (a["fold"].to_numpy() == b["fold"].to_numpy()).all()


def test_split_rejects_bin_without_both_classes():
    df = pd.DataFrame({"pt_bin": np.zeros(10, dtype=np.int8), "label": np.zeros(10, dtype=np.int8),
                       "cand_id": np.arange(10, dtype=np.int64), "event_id": np.arange(10, dtype=np.int64)})
    with pytest.raises(DataError, match="pT bin 0"):
        split_train_test(df, 0.3, 5, 42)


def test_split_rejects_bin_too_small_for_folds():
    df = pd.DataFrame({"pt_bin": np.zeros(10, dtype=np.int8), "label": np.array([1] * 3 + [0] * 7, dtype=np.int8),
                       "cand_id": np.arange(10, dtype=np.int64), "event_id": np.arange(10, dtype=np.int64)})
    with pytest.raises(DataError, match="no signal in folds"):
        split_train_test(df, 0.3, 5, 42)


def test_split_rejects_fold_without_background():
    # Plenty of signal, but the background comes from one collision: it cannot fill 5 folds.
    n = 100
    df = pd.DataFrame({"pt_bin": np.zeros(n, dtype=np.int8), "label": (np.arange(n) % 2).astype(np.int8),
                       "cand_id": np.arange(n, dtype=np.int64), "event_id": np.zeros(n, dtype=np.int64)})
    df.loc[df["label"] == 1, "event_id"] = df["cand_id"]
    with pytest.raises(DataError, match="no background in folds"):
        split_train_test(df, 0.3, 5, 42)


def test_event_ids_follow_runs_of_equal_values_across_chunks():
    values = np.array([5, 5, 7, 7, 7, 5], dtype=np.float32)
    ids = np.arange(10, 16, dtype=np.int64)
    whole, _ = event_ids(values, ids)
    assert whole.tolist() == [10, 10, 12, 12, 12, 15]
    # Cut inside the run of 7s: the second chunk continues the event of the first.
    first, carry = event_ids(values[:3], ids[:3])
    second, _ = event_ids(values[3:], ids[3:], carry)
    assert first.tolist() + second.tolist() == whole.tolist()


def test_load_species_numbers_collisions_independently_of_chunking(make_ao2d, cfg):
    # Collisions of 5 consecutive entries (centrality i // 5); every 10th entry is a signal Xi.
    rows = [{"fCentrality": float(i // 5), "fIsXiMinus": i % 10 == 0} for i in range(2000)]
    trees = list_trees([make_ao2d([rows[:703], rows[703:]])], "DF_", "O2camlcandidates")
    cfg["split"]["event_column"] = "fCentrality"
    for step in ("1 kB", "100 MB"):
        cfg["input"]["step_size"] = step
        df = load_species(trees, cfg, "xi")
        assert (df["event_id"] == df["cand_id"] // 5 * 5).all()


GUARDS = {"min_signal_train": 5, "min_signal_test": 2}


def test_guards_pass_with_enough_signal():
    df = pd.DataFrame(
        {"pt_bin": [0] * 10, "label": [1] * 10, "is_test": [False] * 7 + [True] * 3}
    )
    check_guards(df, [0.5, 1.5], GUARDS, "xi")


def test_guards_report_bin_in_pt_units():
    df = pd.DataFrame(
        {"pt_bin": [0] * 4, "label": [1] * 4, "is_test": [False] * 3 + [True]}
    )
    with pytest.raises(DataError, match=r"xi pT \[0\.5, 1\.5\): signal train=3, test=1"):
        check_guards(df, [0.5, 1.5], GUARDS, "xi")


def test_guards_catch_empty_bin():
    df = pd.DataFrame({"pt_bin": [0] * 10, "label": [1] * 10, "is_test": [False] * 7 + [True] * 3})
    with pytest.raises(DataError, match=r"\[1\.5, 3\.0\): signal train=0"):
        check_guards(df, [0.5, 1.5, 3.0], GUARDS, "xi")


def test_hyperloop_xi_prepared(hyperloop_file, cfg):
    out = prepare_species(list_trees([hyperloop_file], "DF_", "O2camlcandidates"), cfg, "xi")
    assert len(out) == 12017
    assert out.groupby("pt_bin")["label"].sum().tolist() == [1825, 2936, 682]
    assert abs(out["is_test"].mean() - 0.3) < 0.01
    assert set(out["fold"]) == {-1, 0, 1, 2, 3, 4}


@pytest.fixture
def prepared(cfg):
    # Minimal prepared sample: 2 rows per pT bin of the real config, one signal and one background.
    n_bins = len(cfg["species"]["xi"]["pt_bins"]) - 1
    rows = 2 * n_bins
    df = pd.DataFrame({name: np.full(rows, 0.5, dtype=np.float32) for name in [*cfg["features"], *cfg["meta_columns"]]})
    return df.assign(
        pt=np.full(rows, 1.0, dtype=np.float32),
        charge=np.tile(np.array([-1, 1], dtype=np.int8), n_bins),
        label=np.tile(np.array([1, 0], dtype=np.int8), n_bins),
        is_test=np.tile([False, True], n_bins),
        fold=np.tile(np.array([0, -1], dtype=np.int8), n_bins),
        pt_bin=np.repeat(np.arange(n_bins, dtype=np.int8), 2),
        # Offset so that cand_id cannot be confused with the row number.
        cand_id=np.arange(rows, dtype=np.int64) + 100,
        event_id=np.arange(rows, dtype=np.int64) + 100,
        source=np.zeros(rows, dtype=np.int8),
    )


INPUTS = ["/data/AO2D_1.root"]


def test_samples_roundtrip(prepared, cfg, tmp_path):
    manifest = read_manifest(write_samples(prepared, cfg, "xi", INPUTS, tmp_path).parent)
    assert [b["file"].parent.parent.name for b in manifest["bins"]] == ["pt_0.5_1.5", "pt_1.5_3", "pt_3_10"]
    df, meta = read_sample(manifest["bins"][0]["file"], manifest["sample_hash"])
    # Contract with other models: O2 feature order, meta columns, then pt, charge, label, is_test, fold, cand_id,
    # event_id, source; no pt_bin. Meta columns are stored but never listed as features.
    meta_columns = list(cfg["meta_columns"])
    extra = ["pt", "charge", "label", "is_test", "fold", "cand_id", "event_id", "source"]
    assert list(df.columns) == list(cfg["features"]) + meta_columns + extra
    assert manifest["features"] == list(cfg["features"]) and manifest["meta_columns"] == meta_columns
    assert df["cascradius"].dtype == np.float32 and df["label"].dtype == np.int8 and df["fold"].dtype == np.int8
    assert list(df["cand_id"]) == [100, 101] and df["cand_id"].dtype == np.int64
    # Input files by name and size, not by local path (size None: the file does not exist here).
    assert (meta["pt_lo"], meta["pt_hi"], meta["input_files"]) == (0.5, 1.5, [{"name": "AO2D_1.root", "size": None}])
    assert meta["format_version"] == FORMAT_VERSION


def test_manifest_counts(prepared, cfg, tmp_path):
    manifest = read_manifest(write_samples(prepared, cfg, "xi", INPUTS, tmp_path).parent)
    counts = {k: v for k, v in manifest["bins"][0].items() if k.startswith("n_")}
    assert counts == {
        "n_train_signal": 1,
        "n_train_bkg": 0,
        "n_test_signal": 0,
        "n_test_bkg": 1,
        "n_signal_per_fold": [1],
    }


def test_hash_depends_on_config_and_inputs(cfg):
    base = sample_hash(cfg, INPUTS)
    assert sample_hash(cfg, INPUTS) == base
    assert sample_hash(cfg, ["/data/AO2D_2.root"]) != base
    cfg["split"]["random_state"] = 7
    assert sample_hash(cfg, INPUTS) != base


def test_hash_depends_on_data_inputs(cfg):
    base = sample_hash(cfg, INPUTS)
    assert sample_hash(cfg, INPUTS, ["/data/real.root"]) != base
    # Moving a file from MC to data inputs is a different sample.
    assert sample_hash(cfg, [], INPUTS) != base


def test_manifest_records_background_source(prepared, sideband_cfg, tmp_path):
    data = ["/data/real.root"]
    manifest = read_manifest(write_samples(prepared, sideband_cfg, "xi", INPUTS, tmp_path, data).parent)
    assert manifest["bkg_source"] == "data_sidebands"
    assert manifest["data_input_files"] == [{"name": "real.root", "size": None}]
    assert manifest["sample_hash"] == sample_hash(sideband_cfg, INPUTS, data)
    assert manifest["competing_mass_veto"] is None and manifest["preselection"] is None
    assert manifest["tree_creator_cuts"] == sideband_cfg["tree_creator_cuts"]


def test_manifest_records_competing_mass_veto(prepared, cfg, tmp_path):
    veto = {"mass_column": "mass_omega", "pdg_mass": 1.67245, "half_width": 0.008}
    cfg["species"]["xi"]["competing_mass_veto"] = veto
    manifest = read_manifest(write_samples(prepared, cfg, "xi", INPUTS, tmp_path).parent)
    assert manifest["competing_mass_veto"] == veto
    # The veto changes the samples, so it is part of their fingerprint.
    del cfg["species"]["xi"]["competing_mass_veto"]
    assert sample_hash(cfg, INPUTS) != manifest["sample_hash"]


def test_hash_ignores_sign_symmetry(cfg):
    # Acts only in training: the samples on disk stay valid.
    base = sample_hash(cfg, INPUTS)
    cfg["sign_symmetry"] = {"features": ["dcapostopv"]}
    assert sample_hash(cfg, INPUTS) == base
    cfg["significance"] = {"ref_signal_eff": 0.8}  # used only after training
    assert sample_hash(cfg, INPUTS) == base


def test_hash_ignores_model_params(cfg):
    # Choosing another hyperparameter file must not invalidate the samples.
    base = sample_hash(cfg, INPUTS)
    cfg["model_params"] = "model_params_other.yml"
    assert sample_hash(cfg, INPUTS) == base


def test_stale_sample_is_rejected(prepared, cfg, tmp_path):
    manifest = read_manifest(write_samples(prepared, cfg, "xi", INPUTS, tmp_path).parent)
    with pytest.raises(DataError, match="regenerate"):
        read_sample(manifest["bins"][0]["file"], expected_hash="0" * 16)


def test_sample_from_other_format_version_is_rejected(prepared, cfg, tmp_path, monkeypatch):
    manifest = read_manifest(write_samples(prepared, cfg, "xi", INPUTS, tmp_path).parent)
    # Reading with a cascml that expects a newer format.
    monkeypatch.setattr("cascml.data.FORMAT_VERSION", FORMAT_VERSION + 1)
    with pytest.raises(DataError, match=f"format version {FORMAT_VERSION}"):
        read_sample(manifest["bins"][0]["file"])


def test_uniform_from_id_is_uniform_and_reproducible():
    u = uniform_from_id(np.arange(200_000), seed=42)
    assert 0.0 <= u.min() and u.max() < 1.0
    assert np.histogram(u, bins=10, range=(0, 1))[0] == pytest.approx(np.full(10, 20_000), rel=0.03)
    assert np.array_equal(u[1000:1100], uniform_from_id(np.arange(1000, 1100), seed=42))
    assert not np.array_equal(u[:100], uniform_from_id(np.arange(100), seed=43))


SPLIT = {"test_size": 0.3, "n_folds": 5, "random_state": 42}


def test_downsample_keeps_signal_test_and_validation_and_fraction_of_training_background():
    n = 100_000
    frame = pd.DataFrame({"label": np.tile(np.array([0, 0, 0, 1], dtype=np.int8), n // 4),
                          "cand_id": np.arange(n, dtype=np.int64), "event_id": np.arange(n, dtype=np.int64) // 3})
    out = downsample_background(frame, 0.2, SPLIT)
    assert (out["label"] == 1).sum() == n // 4
    fold_in = pd.Series(event_fold(frame.loc[frame["label"] == 0, "event_id"], 0.3, 5, 42)).value_counts()
    fold_out = pd.Series(event_fold(out.loc[out["label"] == 0, "event_id"], 0.3, 5, 42)).value_counts()
    # Test (-1) and validation (0) are kept whole: the validation share stays (1 - test_size) / n_folds.
    assert (fold_out[-1], fold_out[0]) == (fold_in[-1], fold_in[0])
    trained = [1, 2, 3, 4]
    assert fold_out[trained].sum() / fold_in[trained].sum() == pytest.approx(0.2, abs=0.01)


def test_downsample_is_nested_and_identity_at_one():
    frame = pd.DataFrame({"label": np.zeros(10_000, dtype=np.int8), "cand_id": np.arange(10_000, dtype=np.int64),
                          "event_id": np.arange(10_000, dtype=np.int64)})
    split = {**SPLIT, "random_state": 1}
    small = set(downsample_background(frame, 0.1, split)["cand_id"])
    large = set(downsample_background(frame, 0.2, split)["cand_id"])
    assert small < large
    assert downsample_background(frame, 1.0, split) is frame


def test_load_species_downsampling_does_not_depend_on_chunking(make_ao2d, cfg):
    rows = [{"fMassWindows": 1, "fIsXiMinus": i % 10 == 0} for i in range(2000)]
    trees = list_trees([make_ao2d([rows[:700], rows[700:]])], "DF_", "O2camlcandidates")
    cfg["species"]["xi"]["bkg_fraction"] = 0.3
    ids = []
    for step in ("1 kB", "100 MB"):
        cfg["input"]["step_size"] = step
        ids.append(list(load_species(trees, cfg, "xi")["cand_id"]))
    assert ids[0] == ids[1]


def test_downsampling_spares_test_and_validation_background(make_ao2d, cfg):
    rows = [{"fMassWindows": 1, "fIsXiMinus": i % 10 == 0} for i in range(4000)]
    trees = list_trees([make_ao2d([rows])], "DF_", "O2camlcandidates")
    cfg["species"]["xi"]["bkg_fraction"] = 0.1
    split = cfg["split"]
    df = load_species(trees, cfg, "xi").assign(pt_bin=np.int8(0))
    out = split_train_test(df, split["test_size"], split["n_folds"], split["random_state"])
    # No split.event_column: every candidate is its own collision (event_id = cand_id).
    all_bkg_ids = np.array([i for i in range(4000) if i % 10 != 0])
    all_folds = event_fold(all_bkg_ids, split["test_size"], split["n_folds"], split["random_state"])
    bkg = out[out["label"] == 0]
    for k in (-1, 0):  # test and validation kept whole
        assert set(bkg.loc[bkg["fold"] == k, "cand_id"]) == set(all_bkg_ids[all_folds == k])
    n_trained = (bkg["fold"] > 0).sum()
    assert n_trained / (all_folds > 0).sum() == pytest.approx(0.1, abs=0.03)


def _sideband_inputs(make_ao2d, sideband_cfg, tmp_path):
    """Config file with one pT bin, MC with 40 signal and 40 background candidates, data with 60 candidates
    in the sidebands and 20 in the peak."""
    cfg = sideband_cfg
    cfg["species"]["xi"]["pt_bins"] = [0.5, 1.5]
    cfg["guards"] = {"min_signal_train": 10, "min_signal_test": 5}
    config = tmp_path / "analysis.yml"
    config.write_text(yaml.safe_dump(cfg))
    mc = make_ao2d([[{"fIsXiMinus": True}] * 40 + [{"fMXi": 1.35}] * 40], name="mc.root")
    flags = ("fIsXiMinus", "fIsXiPlus", "fIsOmegaMinus", "fIsOmegaPlus")
    data = make_ao2d([[{"fMXi": 1.35}] * 30 + [{"fMXi": 1.29}] * 30 + [{}] * 20], drop=flags, name="data.root")
    return config, mc, data


def test_main_prepare_with_data_sidebands(make_ao2d, sideband_cfg, tmp_path, capsys):
    config, mc, data = _sideband_inputs(make_ao2d, sideband_cfg, tmp_path)
    argv = ["prepare", "-c", str(config), "--input", str(mc), "--data-input", str(data), "--output", str(tmp_path)]
    assert main(argv) == 0
    assert "background from sidebands" in capsys.readouterr().out
    manifest = read_manifest(tmp_path / sideband_cfg["case"] / "xi")
    assert manifest["data_input_files"] == [{"name": data.name, "size": data.stat().st_size}]
    df, _ = read_sample(manifest["bins"][0]["file"], manifest["sample_hash"])
    assert (df.groupby("source")["label"].agg(["size", "sum"]).to_dict("list")) == {"size": [40, 60], "sum": [40, 0]}
    bkg = df[df["source"] == SOURCE_DATA]
    assert (bkg["is_test"] == is_background_test(bkg["event_id"], 0.3, sideband_cfg["split"]["random_state"])).all()


def test_main_prepare_rejects_same_file_as_mc_and_data(make_ao2d, sideband_cfg, tmp_path, capsys):
    config, mc, _ = _sideband_inputs(make_ao2d, sideband_cfg, tmp_path)
    argv = ["prepare", "-c", str(config), "--input", str(mc), "--data-input", str(mc), "--output", str(tmp_path)]
    assert main(argv) == 1
    assert "MC input and as real-data input" in capsys.readouterr().err
