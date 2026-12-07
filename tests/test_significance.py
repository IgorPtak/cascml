import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from conftest import XI_SIDEBANDS
from cascml.apply import APPLIED_META_KEY, applied_path
from cascml.cli import main
from cascml.data import SOURCE_DATA, write_samples
from cascml.export import onnx_file_name, sha256
from cascml.significance import (
    MASS_BIN_WIDTH,
    bkg_in_window,
    count_peak_and_bkg,
    fit_background,
    fit_signal_peak,
    load_applied,
    mass_histogram,
    sideband_bins,
    signal_thresholds,
    significance_for_model,
    significance_scan,
)
from cascml.thresholds import THRESHOLDS_FILE, thresholds_for_model
from cascml.validate import ValidationError, scores_path, thresholds_for_efficiency, write_scores

M = XI_SIDEBANDS["pdg_mass"]
SB = XI_SIDEBANDS


def test_fit_signal_peak_recovers_gaussian():
    rng = np.random.default_rng(0)
    mean, sigma = fit_signal_peak(rng.normal(M + 0.0003, 0.002, 50_000), M)
    assert mean == pytest.approx(M + 0.0003, abs=5e-5)
    assert sigma == pytest.approx(0.002, rel=0.03)


def test_sideband_bins_are_inside_the_sidebands():
    x, _ = mass_histogram([], SB)
    assert x.size == 76  # +-38 MeV in 1 MeV bins
    side = np.abs(x[sideband_bins(x, SB)])
    assert side.min() == pytest.approx(0.0205) and side.max() == pytest.approx(0.0375)
    assert sideband_bins(x, SB).sum() == 36  # 2 x 18 bins


def test_bkg_in_window_of_a_constant_hand_computed():
    # 10 candidates per 1 MeV bin over +-6 MeV: 120 candidates.
    assert bkg_in_window(np.array([0.0, 10.0]), 0.006) == pytest.approx(120)
    # A slope integrates to zero over a symmetric window.
    assert bkg_in_window(np.array([2.0, 10.0]), 0.006) == pytest.approx(120)
    assert bkg_in_window(None, 0.006) == 0.0


def test_fit_background_is_unbiased_with_few_counts():
    # 0.7 candidates per bin on average: a chi2 fit skipping empty bins would overestimate it.
    rng = np.random.default_rng(1)
    x, _ = mass_histogram([], SB)
    x = x[sideband_bins(x, SB)]
    estimates = [bkg_in_window(fit_background(x, rng.poisson(0.7, x.size)), 0.006) for _ in range(400)]
    assert np.mean(estimates) == pytest.approx(0.7 * 12, rel=0.05)


def toy_mass(n_bkg, n_sig, rng, sigma=0.002, slope=-0.3):
    """Linear background in +-38 MeV (accept-reject) plus a Gaussian peak."""
    m = rng.uniform(-0.038, 0.038, 3 * n_bkg)
    keep = rng.uniform(size=m.size) < (1 + slope * m / 0.038) / (1 + abs(slope))
    return np.concatenate([M + m[keep][:n_bkg], rng.normal(M, sigma, n_sig)])


def test_count_peak_and_bkg_recovers_the_signal():
    rng = np.random.default_rng(2)
    mass = toy_mass(200_000, 20_000, rng)
    c = count_peak_and_bkg(mass, SB, 0.006)
    # All but 0.27% of the signal is within 3 sigma.
    assert c["n_window"] - c["bkg"] == pytest.approx(20_000 * 0.9973, abs=4 * np.sqrt(c["n_window"]))


def test_signal_thresholds_agree_with_working_points():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"label": 1, "score": rng.uniform(size=999), "pt_bin": 0})
    effs = [0.55, 0.7, 0.9]
    expected = thresholds_for_efficiency(df, ["pt_bin"], effs)["threshold"].to_numpy()
    assert np.array_equal(signal_thresholds(df["score"], effs), expected)


def toy_scan_inputs(seed=4, n_bkg=300_000, n_sig=30_000):
    """MC signal and data (signal + background) with scores: signal ~ Beta(8, 1), background ~ Beta(1, 3)."""
    rng = np.random.default_rng(seed)
    mc = pd.DataFrame({"pt_bin": 0, "mass_xi": rng.normal(M, 0.002, 50_000), "score": rng.beta(8, 1, 50_000)})
    mass = toy_mass(n_bkg, n_sig, rng)
    score = np.concatenate([rng.beta(1, 3, n_bkg), rng.beta(8, 1, n_sig)])
    data = pd.DataFrame({"pt_bin": 0, "mass_xi": mass, "score": score})
    return mc, data


def test_significance_scan_expected_agrees_with_measured_and_truth():
    mc, data = toy_scan_inputs()
    curve, best = significance_scan(mc, data, SB, count_scale=1.0)
    row = best.iloc[0]
    assert row["peak_sigma"] == pytest.approx(0.002, rel=0.05)
    # Signal at the reference cut: injected signal x 99% x 99.73% (3 sigma).
    assert row["signal_ref"] == pytest.approx(30_000 * 0.99 * 0.9973, rel=0.03)
    assert np.allclose(curve["significance_expected"], curve["significance_measured"], rtol=0.05)
    assert row["significance_expected"] == curve["significance_expected"].max()
    assert not row["at_grid_edge"]


def test_significance_scan_scales_counts():
    mc, data = toy_scan_inputs(n_bkg=100_000, n_sig=10_000)
    curve1, _ = significance_scan(mc, data, SB, count_scale=1.0)
    curve3, _ = significance_scan(mc, data, SB, count_scale=3.0)
    for col in ("signal_expected", "bkg", "signal_measured"):
        assert np.allclose(curve3[col], 3 * curve1[col])
    assert np.allclose(curve3["significance_expected"], np.sqrt(3) * curve1["significance_expected"])


@pytest.fixture
def scored_sample(sideband_cfg, make_sample, tmp_path):
    """Samples with background from data sidebands and scores of a model 'm'; return the species dir."""
    df = make_sample(sideband_cfg, signal_shift=2.0, n_per_bin=4000)
    rng = np.random.default_rng(0)
    bkg = df["label"] == 0
    side = rng.choice([-1, 1], size=len(df)) * rng.uniform(0.021, 0.037, size=len(df))
    df["mass_xi"] = np.where(bkg, M + side, rng.normal(M, 0.002, len(df))).astype(np.float32)
    df.loc[bkg, "source"] = np.int8(SOURCE_DATA)
    sdir = write_samples(df, sideband_cfg, "xi", ["/data/mc.root"], tmp_path, ["/data/real.root"]).parent
    score = 1 / (1 + np.exp(-df[list(sideband_cfg["features"])].sum(axis=1) / 4))
    manifest = json.loads((sdir / "manifest.json").read_text())
    write_scores(scores_path(sdir, "m"), df["cand_id"], score, manifest["sample_hash"], "m")
    return sdir


VALIDATION_FRACTION = 0.7 / 5  # (1 - test_size) / n_folds of the test config


def write_applied(sdir, data, overlap, onnx_sha256=("a", "b", "c")):
    meta = {"training_overlap": overlap, "test_size": 0.3, "input_files": ["/data/real.root"],
            "onnx_sha256": list(onnx_sha256), "validation_fraction": VALIDATION_FRACTION if overlap else None}
    table = pa.Table.from_pandas(data, preserve_index=False)
    table = table.replace_schema_metadata({**table.schema.metadata, APPLIED_META_KEY: json.dumps(meta)})
    path = applied_path(sdir, "m", "data")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def toy_applied(n_bins=3, seed=5):
    rng = np.random.default_rng(seed)
    parts = []
    for b in range(n_bins):
        n_bkg, n_sig = 60_000, 6_000
        parts.append(pd.DataFrame({
            "pt_bin": np.int8(b), "mass_xi": toy_mass(n_bkg, n_sig, rng).astype(np.float32),
            "score": np.concatenate([rng.beta(1, 3, n_bkg), rng.beta(8, 1, n_sig)]),
        }))
    data = pd.concat(parts, ignore_index=True)
    # As apply marks them: test part 30%, validation part 14% (1/5 of the rest), the remaining 56% trained on.
    u = rng.uniform(size=len(data))
    return data.assign(
        cand_id=np.arange(len(data), dtype=np.int64),
        event_id=np.arange(len(data), dtype=np.int64),
        test_part=u < 0.3,
        in_validation=(u >= 0.3) & (u < 0.3 + VALIDATION_FRACTION),
    )


def injected_signal(r):
    """Toy truth: 6000 signal per bin in the whole file with score ~ Beta(8, 1), P(score >= t) = 1 - t**8,
    within +-3 sigma of the peak (99.73%)."""
    return 6000 * (1 - r["ref_threshold"] ** 8) * 0.9973


def test_significance_for_model_never_uses_trained_candidates(scored_sample, sideband_cfg):
    data = toy_applied()
    # Candidates of the training part (neither validation nor test) get a huge fake peak: it must not show up.
    trained = ~data["test_part"] & ~data["in_validation"]
    data.loc[trained & (data.index % 3 == 0), "mass_xi"] = np.float32(M)
    write_applied(scored_sample, data, overlap=True)
    out, doc = significance_for_model(scored_sample, "m", "data", sideband_cfg)
    assert doc["count_scale"] == pytest.approx({"validation": 1 / VALIDATION_FRACTION, "test": 1 / 0.3})
    assert out.is_file() and out.with_suffix(".png").is_file() and out.with_name("data_mass.png").is_file()
    assert len(doc["best"]) == 3 and len(doc["test"]) == 3
    # Both parts scaled back give the injected signal within errors.
    for r, t in zip(doc["best"], doc["test"]):
        assert r["signal_ref"] == pytest.approx(injected_signal(r), rel=0.15)
        assert t["signal_ref"] == pytest.approx(injected_signal(r), rel=0.1)
    # MC efficiency at the chosen threshold: the test set (fold -1) differs from the validation fold 0.
    for t in doc["test"]:
        e, n = t["eff_signal"], t["n_mc_signal"]
        assert t["eff_signal_err"] == pytest.approx(np.sqrt(e * (1 - e) / n))  # binomial
    assert [t["n_mc_signal"] for t in doc["test"]] != [r["n_mc_signal"] for r in doc["best"]]


def test_significance_chooses_on_validation_and_measures_on_test(scored_sample, sideband_cfg):
    data = toy_applied()
    # A fake peak only in the validation part: it moves the choice (validation numbers), not the test numbers.
    fake = data["in_validation"] & (data.index % 2 == 0)
    data.loc[fake, "mass_xi"] = np.float32(M)
    data.loc[fake, "score"] = 0.999  # passes every scanned threshold
    write_applied(scored_sample, data, overlap=True)
    _, doc = significance_for_model(scored_sample, "m", "data", sideband_cfg)
    for r, t in zip(doc["best"], doc["test"]):
        assert t["threshold"] == r["threshold"] and t["pt_bin"] == r["pt_bin"]
        assert r["signal_ref"] > 1.5 * injected_signal(r)
        assert t["signal_ref"] == pytest.approx(injected_signal(r), rel=0.1)


def test_significance_reference_cut_from_the_config(scored_sample, sideband_cfg):
    write_applied(scored_sample, toy_applied(), overlap=True)
    sideband_cfg["significance"] = {"ref_signal_eff": 0.8}
    _, doc = significance_for_model(scored_sample, "m", "data", sideband_cfg)
    assert doc["settings"]["ref_signal_eff"] == 0.8
    for r, t in zip(doc["best"], doc["test"]):
        assert r["ref_eff_signal"] == pytest.approx(0.8, abs=0.01)  # fold 0 MC signal at the reference cut
        # The yield corrected by the efficiency does not depend on the reference cut.
        assert t["signal_ref"] == pytest.approx(injected_signal(r), rel=0.1)


def test_significance_refuses_applied_file_without_validation_part(scored_sample, sideband_cfg):
    write_applied(scored_sample, toy_applied().drop(columns="in_validation"), overlap=True)
    with pytest.raises(ValidationError, match="run cascml apply again"):
        significance_for_model(scored_sample, "m", "data", sideband_cfg)


def test_significance_for_model_without_overlap_splits_the_file_in_halves(scored_sample, sideband_cfg):
    write_applied(scored_sample, toy_applied().drop(columns=["test_part", "in_validation"]), overlap=False)
    _, doc = significance_for_model(scored_sample, "m", "data", sideband_cfg)
    assert doc["count_scale"] == {"validation": 2.0, "test": 2.0}
    for t, r in zip(doc["test"], doc["best"]):
        assert t["signal_ref"] == pytest.approx(injected_signal(r), rel=0.1)


def test_unseen_file_is_split_in_halves_by_collision(scored_sample):
    # Collisions of 4 candidates: each lands whole in the validation or in the test half.
    data = toy_applied().drop(columns=["test_part", "in_validation"])
    data["event_id"] = data["cand_id"] // 4
    write_applied(scored_sample, data, overlap=False)
    parts, _ = load_applied(scored_sample, "m", "data", "mass_xi", seed=42)
    val, test = (data.loc[parts[k][0].index, "event_id"] for k in ("validation", "test"))
    assert not set(val) & set(test)
    assert len(val) / len(data) == pytest.approx(0.5, abs=0.01)


def test_significance_needs_applied_file_and_sidebands(scored_sample, sideband_cfg):
    with pytest.raises(ValidationError, match="cascml apply"):
        significance_for_model(scored_sample, "m", "data", sideband_cfg)
    write_applied(scored_sample, toy_applied(), overlap=True)
    del sideband_cfg["species"]["xi"]["sidebands"]
    with pytest.raises(ValidationError, match="sidebands"):
        significance_for_model(scored_sample, "m", "data", sideband_cfg)


def test_main_significance(scored_sample, sideband_cfg, tmp_path, capsys):
    write_applied(scored_sample, toy_applied(), overlap=True)
    config = tmp_path / "analysis.yml"
    config.write_text(yaml.safe_dump(sideband_cfg))
    argv = ["significance", "-c", str(config), "--output", str(tmp_path), "--model", "m", "--name", "data"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "chosen on the validation part" in out and "test: MC signal eff" in out


def fake_export(sdir):
    """Stand-in for cascml export: one small file per pT bin and export_meta.json; return the SHA-256 list."""
    manifest = json.loads((sdir / "manifest.json").read_text())
    onnx_dir = sdir / "models" / "m" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in manifest["bins"]:
        path = onnx_dir / onnx_file_name("xi", entry["pt_lo"], entry["pt_hi"])
        path.write_bytes(f"model {entry['pt_lo']}".encode())
        records.append({"pt_lo": entry["pt_lo"], "pt_hi": entry["pt_hi"], "file": path.name, "sha256": sha256(path)})
    meta = {"sample_hash": manifest["sample_hash"], "signal_output": "last output tensor, column 1", "bins": records}
    (onnx_dir / "export_meta.json").write_text(json.dumps(meta))
    return [r["sha256"] for r in records]


@pytest.fixture
def significance_done(scored_sample, sideband_cfg):
    """Exported (fake) ONNX files, applied file scored with them and its significance; return the species dir."""
    write_applied(scored_sample, toy_applied(), overlap=True, onnx_sha256=fake_export(scored_sample))
    significance_for_model(scored_sample, "m", "data", sideband_cfg)
    return scored_sample


def test_thresholds_are_the_significance_optimum(significance_done):
    out, doc = thresholds_for_model(significance_done, "m", "data", "onnx")
    assert out == significance_done / "models" / "m" / "onnx" / THRESHOLDS_FILE
    sig = json.loads((out.parent.parent / "applied" / "data_significance.json").read_text())
    assert doc["thresholds"] == [r["threshold"] for r in sig["best"]]
    # The cuts the analysis must repeat before the threshold, from the manifest of the samples.
    assert doc["tree_creator_cuts"]["cascadesetting_cospa"] == 0.9  # as in configs/cascade_analysis.yml
    assert doc["preselection"] is None and doc["competing_mass_veto"] is None
    # Efficiency and significance for the analysis come from the test part, not from the choice.
    assert [b["mc_signal_efficiency"] for b in doc["bins"]] == [t["eff_signal"] for t in sig["test"]]
    assert [b["significance_expected"] for b in doc["bins"]] == [t["significance_expected"] for t in sig["test"]]
    assert json.loads(out.read_text()) == doc
    assert [b["onnx_file"] for b in doc["bins"]] == ["xi_pt_0.5_1.5.onnx", "xi_pt_1.5_3.onnx", "xi_pt_3_10.onnx"]
    assert [b["sha256"] for b in doc["bins"]] == sig["onnx_sha256"]
    assert doc["pt_bins"] == [0.5, 1.5, 3.0, 10.0] and "score >= threshold" in doc["rule"]


def test_thresholds_need_the_significance(scored_sample):
    fake_export(scored_sample)
    with pytest.raises(ValidationError, match="cascml significance --name data"):
        thresholds_for_model(scored_sample, "m", "data", "onnx")


def test_thresholds_refuse_a_changed_onnx_file(significance_done):
    (significance_done / "models" / "m" / "onnx" / "xi_pt_1.5_3.onnx").write_bytes(b"other model")
    with pytest.raises(ValidationError, match="changed after cascml export"):
        thresholds_for_model(significance_done, "m", "data", "onnx")


def test_thresholds_refuse_scores_from_other_onnx_files(significance_done):
    # A new export after the significance: the files are consistent with export_meta.json,
    # but the scores behind the significance came from the old ones.
    onnx_dir = significance_done / "models" / "m" / "onnx"
    (onnx_dir / "xi_pt_1.5_3.onnx").write_bytes(b"retrained model")
    meta = json.loads((onnx_dir / "export_meta.json").read_text())
    meta["bins"][1]["sha256"] = sha256(onnx_dir / "xi_pt_1.5_3.onnx")
    (onnx_dir / "export_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValidationError, match="not computed with the current ONNX files"):
        thresholds_for_model(significance_done, "m", "data", "onnx")


def test_main_thresholds(significance_done, sideband_cfg, tmp_path, capsys):
    config = tmp_path / "analysis.yml"
    config.write_text(yaml.safe_dump(sideband_cfg))
    argv = ["thresholds", "-c", str(config), "--output", str(tmp_path), "--model", "m", "--name", "data"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "thresholds.json" in out and "score >= " in out and "xi_pt_3_10.onnx" in out


def test_thresholds_refuse_a_bin_without_reference_signal(significance_done):
    path = significance_done / "models" / "m" / "applied" / "data_significance.json"
    sig = json.loads(path.read_text())
    sig["best"][0]["signal_ref"] = -529.0
    path.write_text(json.dumps(sig))
    with pytest.raises(ValidationError, match=r"pT bins \[0\]: the signal measured at the reference cut \(validation part\) is not positive"):
        thresholds_for_model(significance_done, "m", "data", "onnx")


def test_thresholds_refuse_a_significance_chosen_on_the_test_part(significance_done):
    path = significance_done / "models" / "m" / "applied" / "data_significance.json"
    sig = json.loads(path.read_text())
    del sig["test"]  # as written by cascml before the validation part existed
    path.write_text(json.dumps(sig))
    with pytest.raises(ValidationError, match="chose its thresholds on the test part"):
        thresholds_for_model(significance_done, "m", "data", "onnx")
