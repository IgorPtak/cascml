import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cascml.cli import main
from cascml.data import write_samples
from cascml.validate import (
    SENTINEL_THRESHOLD,
    ValidationError,
    attach_scores,
    auc_table,
    bootstrap_auc,
    compute_metrics,
    delong_auc,
    delong_components,
    efficiency_table,
    ks_train_test,
    load_validation_frame,
    mass_correlation_table,
    mass_sculpting_table,
    read_scores,
    roc_auc,
    scores_path,
    sentinel_table,
    thresholds_for_efficiency,
    write_scores,
    validate_model
)

HASH = "abc123"


@pytest.fixture
def sample():
    # cand_id with gaps, as after selection: candidates outside the mass window were removed.
    return pd.DataFrame({
        "cand_id": np.array([3, 7, 8, 12, 20, 21], dtype=np.int64),
        "label": np.array([1, 0, 1, 0, 1, 0], dtype=np.int8),
        "pt_bin": np.array([0, 0, 0, 1, 1, 1], dtype=np.int8),
    })


def good_scores(sample):
    return pd.DataFrame({"cand_id": sample["cand_id"], "score": np.linspace(0.0, 1.0, len(sample))})


def test_scores_roundtrip(tmp_path):
    path = scores_path(tmp_path / "xi", "dummy")
    write_scores(path, [5, 1, 9], [0.1, 0.9, 0.5], sample_hash=HASH, model_name="dummy")
    df, meta = read_scores(path)
    assert path == tmp_path / "xi" / "models" / "dummy" / "scores.parquet"
    assert df["cand_id"].dtype == np.int64
    assert df["score"].dtype == np.float64
    assert list(df["cand_id"]) == [5, 1, 9]
    assert meta == {"sample_hash": HASH, "model": "dummy"}


def test_read_scores_rejects_foreign_parquet(tmp_path):
    path = tmp_path / "other.parquet"
    pd.DataFrame({"cand_id": [1], "score": [0.5]}).to_parquet(path)
    with pytest.raises(ValidationError, match="not a cascml score file"):
        read_scores(path)


def test_attach_scores_joins_by_cand_id_not_by_order(sample):
    scores = pd.DataFrame({"cand_id": sample["cand_id"], "score": sample["label"].astype(float)})
    out = attach_scores(sample, scores.iloc[::-1], {"sample_hash": HASH}, HASH)
    assert list(out["cand_id"]) == list(sample["cand_id"])
    assert (out["score"] == out["label"]).all()


def test_attach_scores_rejects_other_sample_hash(sample):
    with pytest.raises(ValidationError, match="recompute the scores"):
        attach_scores(sample, good_scores(sample), {"sample_hash": "other"}, HASH)


@pytest.mark.parametrize("corrupt, message", [
    (lambda s: s.assign(score=s["score"].where(s.index != 2, np.nan)), "not finite"),
    (lambda s: s.assign(score=s["score"].where(s.index != 2, np.inf)), "not finite"),
    (lambda s: pd.concat([s, s.iloc[:1]]), "duplicated"),
    (lambda s: pd.concat([s, pd.DataFrame({"cand_id": [999], "score": [0.5]})]), "not in the sample"),
    (lambda s: s.iloc[1:], "without a score"),
], ids=["nan", "inf", "duplicate", "unknown", "missing"])
def test_attach_scores_rejects_bad_scores(sample, corrupt, message):
    with pytest.raises(ValidationError, match=message):
        attach_scores(sample, corrupt(good_scores(sample)), {"sample_hash": HASH}, HASH)


def test_roc_auc_hand_computed():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


@pytest.mark.parametrize("score, expected", [
    ([0.1, 0.2, 0.8, 0.9], 1.0),
    ([0.9, 0.8, 0.2, 0.1], 0.0),
    ([0.5, 0.5, 0.5, 0.5], 0.5),
], ids=["perfect", "inverted", "constant"])
def test_roc_auc_limits(score, expected):
    assert roc_auc([0, 0, 1, 1], score) == pytest.approx(expected)


def test_roc_auc_random_score_is_near_half():
    rng = np.random.default_rng(1)
    label = rng.integers(0, 2, size=20_000)
    assert roc_auc(label, rng.random(20_000)) == pytest.approx(0.5, abs=0.02)


def test_roc_auc_depends_only_on_order():
    label = [0, 1, 0, 1, 1, 0]
    score = np.array([0.2, 0.7, 0.4, 0.9, 0.3, 0.1])
    assert roc_auc(label, score) == pytest.approx(roc_auc(label, np.log(score) * 100 - 7))


def test_roc_auc_rejects_single_class():
    with pytest.raises(ValidationError, match="both classes"):
        roc_auc([1, 1, 1], [0.2, 0.5, 0.9])


def test_auc_table_per_bin():
    df = pd.DataFrame({
        "pt_bin": [0, 0, 0, 1, 1, 1, 1],
        "label":  [0, 1, 1, 0, 0, 1, 1],
        "score":  [0.1, 0.8, 0.9, 0.9, 0.8, 0.2, 0.1],
    })
    table = auc_table(df, by=["pt_bin"])
    assert list(table["pt_bin"]) == [0, 1]
    assert list(table["n_signal"]) == [2, 2]
    assert list(table["n_bkg"]) == [1, 2]
    assert list(table["auc"]) == pytest.approx([1.0, 0.0])


def test_pr_auc_hand_computed():
    # by score: 0.8 sig, 0.4 bkg, 0.35 sig, 0.1 bkg -> precision 1 at recall 1/2, 2/3 at recall 1
    df = pd.DataFrame({"pt_bin": 0, "label": [0, 0, 1, 1], "score": [0.1, 0.4, 0.35, 0.8]})
    assert auc_table(df, by=["pt_bin"])["pr_auc"].iloc[0] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_pr_auc_depends_on_signal_fraction_roc_auc_does_not():
    # The same classifier on a sample with 10x more background: why pr_auc must not be compared across bins.
    label, score = random_case(2000, 12)
    score = score + 0.5 * label
    bkg = label == 0
    more_bkg = pd.DataFrame({
        "pt_bin": 0,
        "label": np.concatenate([label] + [label[bkg]] * 9),
        "score": np.concatenate([score] + [score[bkg]] * 9),
    })
    base = auc_table(pd.DataFrame({"pt_bin": 0, "label": label, "score": score}), by=["pt_bin"]).iloc[0]
    diluted = auc_table(more_bkg, by=["pt_bin"]).iloc[0]
    assert diluted["auc"] == pytest.approx(base["auc"])
    assert diluted["pr_auc"] < base["pr_auc"] - 0.1


def random_case(n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n), rng.random(n)


def test_bootstrap_interval_contains_estimate():
    label, score = random_case(2000, 1)
    auc, lo, hi = bootstrap_auc(label, score + 0.3 * label, n_boot=200, ci=0.95)
    assert lo < auc < hi


def test_bootstrap_coverage_for_random_classifier():
    rng = np.random.default_rng(10)
    n_repeats = 100
    hits = 0
    for r in range(n_repeats):
        label = rng.integers(0, 2, size=200)
        _, lo, hi = bootstrap_auc(label, rng.random(200), n_boot=100, ci=0.95, seed=r)
        hits += lo <= 0.5 <= hi
    assert 0.88 <= hits / n_repeats <= 1.0


def test_bootstrap_interval_shrinks_with_statistics():
    widths = []
    for n in (1000, 4000):
        label, score = random_case(n, 3)
        _, lo, hi = bootstrap_auc(label, score + 0.3 * label, n_boot=200, ci=0.95)
        widths.append(hi - lo)
    assert widths[1] == pytest.approx(widths[0] / 2, rel=0.3)


def test_bootstrap_perfect_classifier_has_no_spread():
    assert bootstrap_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n_boot=50, ci=0.95) == (1.0, 1.0, 1.0)


def test_bootstrap_is_reproducible():
    label, score = random_case(500, 4)
    assert bootstrap_auc(label, score, 100, 0.95, seed=7) == bootstrap_auc(label, score, 100, 0.95, seed=7)


def test_delong_components_hand_computed():
    # signal 0.8 beats both bkg (1), signal 0.4 beats only 0.2 (1/2); bkg 0.6 is below one of two signals (1/2).
    auc, v10, v01 = delong_components([1, 1, 0, 0], [0.8, 0.4, 0.6, 0.2])
    assert auc == 0.75
    assert v10.tolist() == [1.0, 0.5]
    assert v01.tolist() == [0.5, 1.0]


def test_delong_ties_count_one_half():
    auc, v10, v01 = delong_components([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    assert auc == 0.5
    assert v10.tolist() == v01.tolist() == [0.5, 0.5]


def test_delong_auc_equals_sklearn_with_ties():
    # BDT scores repeat (finitely many leaves), so ties are the normal case.
    label, score = random_case(5000, 8)
    score = np.round(score + 0.3 * label, 1)
    assert delong_auc(label, score, ci=0.95)[0] == pytest.approx(roc_auc(label, score), abs=1e-12)


def test_delong_width_agrees_with_bootstrap():
    label, score = random_case(4000, 9)
    score = score + 0.3 * label
    _, d_lo, d_hi = delong_auc(label, score, ci=0.95)
    _, b_lo, b_hi = bootstrap_auc(label, score, n_boot=500, ci=0.95)
    assert d_hi - d_lo == pytest.approx(b_hi - b_lo, rel=0.2)


def test_delong_coverage_for_random_classifier():
    rng = np.random.default_rng(11)
    n_repeats = 300
    hits = 0
    for _ in range(n_repeats):
        label = rng.integers(0, 2, size=200)
        _, lo, hi = delong_auc(label, rng.random(200), ci=0.95)
        hits += lo <= 0.5 <= hi
    assert 0.91 <= hits / n_repeats <= 0.99


def test_delong_perfect_classifier_has_no_spread():
    assert delong_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], ci=0.95) == (1.0, 1.0, 1.0)


def test_delong_single_signal_gives_finite_interval():
    _, lo, hi = delong_auc([1, 0, 0, 0, 0], [0.5, 0.1, 0.7, 0.3, 0.2], ci=0.95)
    assert 0.0 <= lo <= hi <= 1.0


def test_delong_rejects_single_class():
    with pytest.raises(ValidationError, match="both classes"):
        delong_auc([1, 1, 1], [0.1, 0.2, 0.3], ci=0.95)


@pytest.mark.parametrize("method", ["delong", "bootstrap"])
def test_auc_table_with_interval(method):
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "pt_bin": np.repeat([0, 1], 500),
        "label": rng.integers(0, 2, size=1000),
        "score": rng.random(1000),
    })
    table = auc_table(df, by=["pt_bin"], ci_method=method, ci_level=0.95, n_boot=50)
    assert list(table.columns) == ["pt_bin", "n_signal", "n_bkg", "auc", "auc_lo", "auc_hi", "pr_auc"]
    assert (table["auc_lo"] <= table["auc"]).all()
    assert (table["auc"] <= table["auc_hi"]).all()


def test_auc_table_without_method_has_no_interval():
    df = pd.DataFrame({"pt_bin": [0, 0, 0, 0], "label": [0, 0, 1, 1], "score": [0.1, 0.4, 0.35, 0.8]})
    assert list(auc_table(df, by=["pt_bin"]).columns) == ["pt_bin", "n_signal", "n_bkg", "auc", "pr_auc"]


def test_auc_table_rejects_unknown_method():
    df = pd.DataFrame({"pt_bin": [0, 0], "label": [0, 1], "score": [0.1, 0.8]})
    with pytest.raises(ValidationError, match="unknown AUC interval method"):
        auc_table(df, by=["pt_bin"], ci_method="wilson")


def ten_signals_ten_bkg():
    return pd.DataFrame({
        "pt_bin": 0,
        "label": [1] * 10 + [0] * 10,
        "score": list(np.arange(1, 11) / 10) + list(np.arange(10) / 20),
    })


def test_threshold_keeps_target_fraction_of_signal():
    t = thresholds_for_efficiency(ten_signals_ten_bkg(), by=["pt_bin"], targets=[0.7, 0.9])
    assert list(t.columns) == ["pt_bin", "target", "threshold"]
    assert list(t["threshold"]) == pytest.approx([0.4, 0.2])


def test_threshold_with_ties_keeps_at_least_target():
    df = pd.DataFrame({"pt_bin": 0, "label": [1, 1, 1, 1, 0], "score": [0.9, 0.5, 0.5, 0.5, 0.1]})
    t = thresholds_for_efficiency(df, by=["pt_bin"], targets=[0.5])
    eff = efficiency_table(df, t, by=["pt_bin"])
    assert eff["eff_signal"].iloc[0] == 1.0


def test_threshold_is_not_spoiled_by_float_rounding():
    # 0.55 * 100 == 55.00000000000001 in floating point
    df = pd.DataFrame({"pt_bin": 0, "label": 1, "score": np.arange(100) / 100})
    t = thresholds_for_efficiency(df, by=["pt_bin"], targets=[0.55])
    assert (df["score"] >= t["threshold"].iloc[0]).sum() == 55


def test_threshold_rejects_group_without_signal():
    df = pd.DataFrame({"pt_bin": [0, 0, 1], "label": [1, 0, 0], "score": [0.9, 0.1, 0.5]})
    with pytest.raises(ValidationError, match="no signal"):
        thresholds_for_efficiency(df, by=["pt_bin"], targets=[0.8])


def test_efficiency_table_hand_computed():
    df = ten_signals_ten_bkg()
    t = thresholds_for_efficiency(df, by=["pt_bin"], targets=[0.7])
    row = efficiency_table(df, t, by=["pt_bin"]).iloc[0]
    assert row["eff_signal"] == pytest.approx(0.7)
    assert row["eff_bkg"] == pytest.approx(0.2)
    assert row["eff_signal_err"] == pytest.approx(np.sqrt(0.7 * 0.3 / 10))
    assert (row["n_signal"], row["n_bkg"]) == (10, 10)
    assert row["bkg_rejection"] == pytest.approx(5.0)


def test_bkg_rejection_is_none_when_no_background_passes():
    df = pd.DataFrame({"pt_bin": 0, "label": [0, 0, 1, 1], "score": [0.1, 0.2, 0.8, 0.9]})
    t = thresholds_for_efficiency(df, by=["pt_bin"], targets=[0.5])
    row = efficiency_table(df, t, by=["pt_bin"]).iloc[0]
    assert row["eff_bkg"] == 0.0
    assert row["bkg_rejection"] is None


def test_efficiency_table_per_charge_with_thresholds_per_bin():
    df = pd.DataFrame({
        "pt_bin": 0,
        "charge": [-1, -1, -1, -1, 1, 1, 1, 1],
        "label":  [1, 1, 0, 0, 1, 1, 0, 0],
        "score":  [0.9, 0.8, 0.1, 0.2, 0.9, 0.3, 0.1, 0.6],
    })
    t = pd.DataFrame({"pt_bin": [0], "target": [0.8], "threshold": [0.5]})
    eff = efficiency_table(df, t, by=["pt_bin", "charge"])
    assert list(eff["charge"]) == [-1, 1]
    assert list(eff["eff_signal"]) == pytest.approx([1.0, 0.5])
    assert list(eff["eff_bkg"]) == pytest.approx([0.0, 0.5])


def test_efficiency_table_rejects_threshold_keys_outside_grouping():
    df = ten_signals_ten_bkg().assign(charge=1)
    t = thresholds_for_efficiency(df, by=["pt_bin", "charge"], targets=[0.8])
    with pytest.raises(ValidationError, match="subset"):
        efficiency_table(df, t, by=["pt_bin"])


def test_efficiency_table_rejects_group_without_a_class():
    df = pd.DataFrame({"pt_bin": 0, "charge": [-1, -1, 1], "label": [1, 0, 0], "score": [0.9, 0.1, 0.5]})
    t = pd.DataFrame({"pt_bin": [0], "target": [0.8], "threshold": [0.5]})
    with pytest.raises(ValidationError, match="need both"):
        efficiency_table(df, t, by=["pt_bin", "charge"])


def test_threshold_from_validation_holds_on_independent_test():
    rng = np.random.default_rng(3)

    def sample(n):
        label = rng.integers(0, 2, size=n)
        return pd.DataFrame({"pt_bin": 0, "label": label, "score": rng.normal(label, 1.0)})

    t = thresholds_for_efficiency(sample(20_000), by=["pt_bin"], targets=[0.8])
    row = efficiency_table(sample(20_000), t, by=["pt_bin"]).iloc[0]
    assert abs(row["eff_signal"] - 0.8) < 3 * row["eff_signal_err"] + 0.01


def make_folds(rng, n, shift_train=0.0):
    label = rng.integers(0, 2, size=n)
    fold = rng.choice([-1, 0, 1, 2, 3, 4], size=n)
    score = rng.normal(label, 1.0) + shift_train * (fold >= 1)
    return pd.DataFrame({"pt_bin": 0, "label": label, "fold": fold, "score": score})


def test_ks_table_columns_and_counts():
    df = make_folds(np.random.default_rng(0), 3000)
    table = ks_train_test(df, by=["pt_bin"])
    assert list(table.columns) == ["pt_bin", "class", "n_train", "n_test", "ks_stat", "p_value"]
    assert list(table["class"]) == ["signal", "bkg"]
    sig = df[df["label"] == 1]
    assert table["n_train"].iloc[0] == (sig["fold"] >= 1).sum()
    assert table["n_test"].iloc[0] == (sig["fold"] == -1).sum()


def test_ks_ignores_validation_fold():
    df = make_folds(np.random.default_rng(1), 3000)
    df.loc[df["fold"] == 0, "score"] += 100.0
    assert ks_train_test(df, by=["pt_bin"])["ks_stat"].max() < 0.1


def test_ks_detects_overtraining():
    table = ks_train_test(make_folds(np.random.default_rng(2), 20_000, shift_train=0.3), by=["pt_bin"])
    assert (table["p_value"] < 1e-6).all()


def test_ks_p_values_are_uniform_without_overtraining():
    rng = np.random.default_rng(3)
    p = np.concatenate([ks_train_test(make_folds(rng, 600), by=["pt_bin"])["p_value"].to_numpy() for _ in range(200)])
    assert 0.02 <= (p < 0.05).mean() <= 0.09
    assert 0.40 <= (p < 0.5).mean() <= 0.60


def test_ks_rejects_group_without_test_candidates():
    df = make_folds(np.random.default_rng(4), 200)
    df.loc[df["label"] == 1, "fold"] = 1
    with pytest.raises(ValidationError, match="need both"):
        ks_train_test(df, by=["pt_bin"])


def test_sentinel_table_counts_per_group_and_class():
    df = pd.DataFrame({
        "pt_bin": [0, 0, 0, 0, 1, 1],
        "label":  [1, 1, 0, 0, 1, 0],
        "a":      [1000.0, 0.5, 1000.0, 1000.0, 0.1, 0.2],
        "b":      [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    table = sentinel_table(df, ["a", "b"], by=["pt_bin"])
    assert list(table.columns) == ["pt_bin", "class", "feature", "n", "n_sentinel", "fraction"]
    a = table[table["feature"] == "a"].set_index(["pt_bin", "class"])
    assert a.loc[(0, "signal"), "n_sentinel"] == 1
    assert a.loc[(0, "signal"), "fraction"] == pytest.approx(0.5)
    assert a.loc[(0, "bkg"), "n_sentinel"] == 2
    assert a.loc[(1, "signal"), "n_sentinel"] == 0
    assert (table.loc[table["feature"] == "b", "n_sentinel"] == 0).all()
    assert len(table) == 2 * 2 * 2


@pytest.mark.parametrize("value, counted", [
    (999.0, True), (998.9, False), (-1000.0, True), (1e6, True), (0.0, False),
], ids=["at-threshold", "below", "negative", "huge", "zero"])
def test_sentinel_threshold_boundary(value, counted):
    df = pd.DataFrame({"pt_bin": [0, 0], "label": [1, 0], "a": [value, 0.0]})
    table = sentinel_table(df, ["a"], by=["pt_bin"])
    assert table.loc[table["class"] == "signal", "n_sentinel"].iloc[0] == int(counted)


def test_sentinel_threshold_value():
    assert SENTINEL_THRESHOLD == 999.0


@pytest.fixture
def species_dir(cfg, tmp_path, make_sample):
    df = make_sample(cfg)
    manifest_path = write_samples(df, cfg, "xi", [Path("/data/fake.root")], tmp_path)
    return manifest_path.parent, df


def test_load_validation_frame_joins_scores(species_dir):
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    write_scores(scores_path(sdir, "perfect"), df["cand_id"], df["label"], sample_hash, "perfect")
    frame, manifest, meta = load_validation_frame(sdir, "perfect")
    assert len(frame) == len(df)
    assert sorted(frame["pt_bin"].unique()) == [0, 1, 2]
    assert (frame["score"] == frame["label"]).all()
    assert meta["model"] == "perfect"
    assert manifest["sample_hash"] == sample_hash


def test_load_validation_frame_without_scores(species_dir):
    sdir, _ = species_dir
    with pytest.raises(ValidationError, match="no scores for model 'missing'"):
        load_validation_frame(sdir, "missing")


def test_load_validation_frame_without_samples(tmp_path):
    with pytest.raises(ValidationError, match="run cascml prepare"):
        load_validation_frame(tmp_path / "nothing", "perfect")


def test_compute_metrics_perfect_model_is_json_ready(species_dir, cfg):
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    score = df["label"] + 0.1 * df["pt"]
    write_scores(scores_path(sdir, "perfect"), df["cand_id"], score, sample_hash, "perfect")
    frame, _, _ = load_validation_frame(sdir, "perfect")
    metrics = compute_metrics(frame, list(cfg["features"]), working_points=[0.8])
    assert set(metrics) == {
        "auc_test", "auc_test_by_charge", "auc_train", "working_points_test",
        "working_points_test_by_charge", "ks_train_test", "sentinels",
    }
    assert [row["auc"] for row in metrics["auc_test"]] == pytest.approx([1.0, 1.0, 1.0])
    assert len(metrics["auc_test_by_charge"]) == 6
    assert all(row["eff_bkg"] == 0.0 for row in metrics["working_points_test"])
    # A perfect model passes no background: bkg_rejection is null, and the document is strict JSON.
    assert all(row["bkg_rejection"] is None for row in metrics["working_points_test"])
    json.dumps(metrics, allow_nan=False)


def test_compute_metrics_mixed_null_and_numbers_is_strict_json(species_dir, cfg):
    # Perfect in pT bin 0 (bkg_rejection None), noisy elsewhere (a number): pandas would turn None into NaN.
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    noisy = 0.5 * df["label"] + np.random.default_rng(3).random(len(df))  # classes overlap
    score = np.where(df["pt_bin"] == 0, df["label"], noisy)
    write_scores(scores_path(sdir, "m"), df["cand_id"], score, sample_hash, "m")
    frame, _, _ = load_validation_frame(sdir, "m")
    metrics = compute_metrics(frame, list(cfg["features"]), working_points=[0.8])
    rejection = [row["bkg_rejection"] for row in metrics["working_points_test"]]
    assert rejection[0] is None
    assert all(isinstance(r, float) for r in rejection[1:])
    json.dumps(metrics, allow_nan=False)


def test_validate_model_writes_metrics_json(species_dir, cfg):
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    write_scores(scores_path(sdir, "perfect"), df["cand_id"], df["label"] + 0.1 * df["pt"], sample_hash, "perfect")
    path, doc = validate_model(sdir, "perfect", cfg)
    assert path == sdir / "models" / "perfect" / "metrics.json"
    on_disk = json.loads(path.read_text())
    assert on_disk == doc
    assert on_disk["sample_hash"] == sample_hash
    assert on_disk["auc_ci"] == {"method": "delong", "level": 0.95}
    assert len(on_disk["auc_test"]) == len(cfg["species"]["xi"]["pt_bins"]) - 1
    plots = sorted(p.name for p in (path.parent / "plots").iterdir())
    assert plots == ["efficiency_vs_threshold.png", "mass_sculpting.png", "roc.png", "score_train_test.png"]


def test_validate_model_records_bootstrap_settings(species_dir, cfg):
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    write_scores(scores_path(sdir, "m"), df["cand_id"], df["label"] + 0.1 * df["pt"], sample_hash, "m")
    cfg["validation"]["auc_ci"]["method"] = "bootstrap"
    cfg["validation"]["bootstrap"]["n"] = 20
    _, doc = validate_model(sdir, "m", cfg)
    assert doc["auc_ci"] == {"method": "bootstrap", "level": 0.95, "n_boot": 20, "seed": cfg["split"]["random_state"]}
    assert all("auc_lo" in row for row in doc["auc_test"])


def test_main_validate(species_dir, cfg, tmp_path, capsys):
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    write_scores(scores_path(sdir, "perfect"), df["cand_id"], df["label"] + 0.1 * df["pt"], sample_hash, "perfect")
    config = tmp_path / "analysis.yml"
    config.write_text(yaml.safe_dump(cfg))
    assert main(["validate", "-c", str(config), "--output", str(tmp_path), "--model", "perfect"]) == 0
    assert "test AUC 1.000" in capsys.readouterr().out
    assert (sdir / "models" / "perfect" / "metrics.json").is_file()


def test_main_validate_without_scores_returns_1(species_dir, cfg, tmp_path, capsys):
    config = tmp_path / "analysis.yml"
    config.write_text(yaml.safe_dump(cfg))
    assert main(["validate", "-c", str(config), "--output", str(tmp_path), "--model", "missing"]) == 1
    assert "no scores for model 'missing'" in capsys.readouterr().err


def test_mass_sculpting_detects_bump_in_middle():
    rng = np.random.default_rng(10)
    n = 4000
    mass = rng.uniform(1.26, 1.38, size=n)
    # Symmetric bump around 1.32: monotonic correlation is ~0, but KS detects sculpting.
    score = np.exp(-((mass - 1.32) / 0.015) ** 2) + rng.normal(0.0, 0.05, size=n)
    df = pd.DataFrame({
        "pt_bin": 0,
        "label": np.zeros(n, dtype=np.int8),
        "mass_xi": mass,
        "score": score,
    })
    thr = pd.DataFrame({"pt_bin": [0], "target": [0.8], "threshold": [0.5]})
    row = mass_sculpting_table(df, thr, "mass_xi", by=["pt_bin"]).iloc[0]
    assert row["n_bkg_passed"] > 0 and row["n_bkg_rejected"] > 0
    assert row["ks_stat"] > 0.1
    assert row["p_value"] < 1e-6


def test_mass_sculpting_p_values_are_uniform_without_sculpting():
    rng = np.random.default_rng(11)
    n = 600
    thr = pd.DataFrame({"pt_bin": [0], "target": [0.8], "threshold": [0.5]})
    p_values = []
    for _ in range(200):
        df = pd.DataFrame({
            "pt_bin": 0,
            "label": np.zeros(n, dtype=np.int8),
            "mass_xi": rng.uniform(1.26, 1.38, size=n),
            "score": rng.uniform(0.0, 1.0, size=n),
        })
        p_values.append(mass_sculpting_table(df, thr, "mass_xi", by=["pt_bin"])["p_value"].iloc[0])
    p = np.asarray(p_values)
    assert 0.02 <= (p < 0.05).mean() <= 0.09
    assert 0.40 <= (p < 0.5).mean() <= 0.60


@pytest.mark.parametrize("threshold, passed, rejected", [
    (0.95, 0, 4),
    (0.05, 4, 0),
], ids=["all-rejected", "all-passed"])
def test_mass_sculpting_handles_all_rejected_or_all_passed(threshold, passed, rejected):
    df = pd.DataFrame({
        "pt_bin": 0,
        "label": [0, 0, 0, 0],
        "mass_xi": [1.28, 1.30, 1.34, 1.36],
        "score": [0.2, 0.4, 0.6, 0.8],
    })
    thr = pd.DataFrame({"pt_bin": [0], "target": [0.8], "threshold": [threshold]})
    row = mass_sculpting_table(df, thr, "mass_xi", by=["pt_bin"]).iloc[0]
    assert row["n_bkg_passed"] == passed
    assert row["n_bkg_rejected"] == rejected
    assert row["ks_stat"] is None
    assert row["p_value"] is None


def test_mass_sculpting_rejects_missing_column_and_empty_bkg():
    df = pd.DataFrame({"pt_bin": [0, 0], "label": [1, 1], "mass_xi": [1.32, 1.33], "score": [0.8, 0.9]})
    thr = pd.DataFrame({"pt_bin": [0], "target": [0.8], "threshold": [0.5]})
    with pytest.raises(ValidationError, match="missing mass column"):
        mass_sculpting_table(df, thr, "mass_omega", by=["pt_bin"])
    with pytest.raises(ValidationError, match="no background"):
        mass_sculpting_table(df, thr, "mass_xi", by=["pt_bin"])


def test_mass_correlation_detects_monotonic_tilt_and_ignores_signal():
    rng = np.random.default_rng(12)
    n = 1000
    mass_bkg = rng.uniform(1.26, 1.38, size=n)
    mass_sig = rng.normal(1.322, 0.003, size=n)
    tilted_bkg = pd.DataFrame({
        "pt_bin": 0,
        "label": np.zeros(n, dtype=np.int8),
        "mass_xi": mass_bkg,
        "score": (mass_bkg - 1.26) / 0.12 + rng.normal(0.0, 0.05, size=n),
    })
    row_tilted = mass_correlation_table(tilted_bkg, "mass_xi", by=["pt_bin"]).iloc[0]
    assert row_tilted["spearman_r"] > 0.7
    assert row_tilted["p_value"] < 1e-6

    flat_bkg_strong_sig = pd.DataFrame({
        "pt_bin": 0,
        "label": np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)]),
        "mass_xi": np.concatenate([mass_bkg, mass_sig]),
        "score": np.concatenate([rng.uniform(0.0, 0.5, size=n), (mass_sig - 1.30) * 10.0]),
    })
    row_flat = mass_correlation_table(flat_bkg_strong_sig, "mass_xi", by=["pt_bin"]).iloc[0]
    assert abs(row_flat["spearman_r"]) < 0.15


def test_mass_correlation_handles_constant_score():
    df = pd.DataFrame({
        "pt_bin": 0,
        "label": [0, 0, 0],
        "mass_xi": [1.28, 1.32, 1.36],
        "score": [0.5, 0.5, 0.5],
    })
    row = mass_correlation_table(df, "mass_xi", by=["pt_bin"]).iloc[0]
    assert row["n_bkg"] == 3
    assert row["spearman_r"] is None
    assert row["p_value"] is None


def test_validate_model_includes_mass_sculpting_when_present_and_omits_when_absent(species_dir, cfg, tmp_path, make_sample):
    sdir, df = species_dir
    sample_hash = json.loads((sdir / "manifest.json").read_text())["sample_hash"]
    score = 0.5 * df["label"] + np.random.default_rng(21).uniform(0.0, 0.5, size=len(df))
    write_scores(scores_path(sdir, "m"), df["cand_id"], score, sample_hash, "m")
    path, doc = validate_model(sdir, "m", cfg)
    assert doc["mass_column"] == "mass_xi"
    assert len(doc["mass_sculpting_test"]) == len(cfg["validation"]["working_points"]) * (len(cfg["species"]["xi"]["pt_bins"]) - 1)
    assert len(doc["mass_corr_test"]) == len(cfg["species"]["xi"]["pt_bins"]) - 1
    assert (path.parent / "plots" / "mass_sculpting.png").is_file()
    json.dumps(doc, allow_nan=False)

    no_meta_cfg = {**cfg, "case": "no_meta", "meta_columns": {}}
    df_no_meta = make_sample(no_meta_cfg)
    sdir_no_meta = write_samples(df_no_meta, no_meta_cfg, "xi", [Path("/data/fake.root")], tmp_path / "no_meta").parent
    hash_no_meta = json.loads((sdir_no_meta / "manifest.json").read_text())["sample_hash"]
    write_scores(scores_path(sdir_no_meta, "m"), df_no_meta["cand_id"], df_no_meta["label"] + 0.1 * df_no_meta["pt"], hash_no_meta, "m")
    path_no_meta, doc_no_meta = validate_model(sdir_no_meta, "m", no_meta_cfg)
    assert "mass_column" not in doc_no_meta
    assert "mass_sculpting_test" not in doc_no_meta
    assert "mass_corr_test" not in doc_no_meta
    assert not (path_no_meta.parent / "plots" / "mass_sculpting.png").exists()
