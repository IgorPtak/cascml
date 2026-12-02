import copy

import numpy as np

from cascml.plots import PLOTS, write_plots
from cascml.validate import compute_metrics


def test_write_plots_with_a_single_pt_bin(cfg, make_sample, tmp_path):
    # Many bins are covered by test_validate; one bin makes fig.subplots return a bare Axes, not an array.
    cfg = copy.deepcopy(cfg)
    cfg["species"]["xi"]["pt_bins"] = [0.5, 10.0]
    df = make_sample(cfg, signal_shift=0.5)
    df["score"] = np.random.default_rng(1).uniform(size=len(df))
    metrics = compute_metrics(df, list(cfg["features"]), working_points=[0.8])
    paths = write_plots(df, {"model": "m", "pt_bins": [0.5, 10.0], **metrics}, tmp_path)
    assert sorted(p.name for p in paths) == sorted(f"{name}.png" for name in PLOTS)
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in paths)


def test_write_plots_draws_mass_sculpting_with_single_pt_bin(cfg, make_sample, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg["species"]["xi"]["pt_bins"] = [0.5, 10.0]
    df = make_sample(cfg, signal_shift=0.5)
    df["score"] = np.random.default_rng(1).uniform(size=len(df))
    metrics = compute_metrics(df, list(cfg["features"]), working_points=[0.8], mass_col="mass_xi")
    paths = write_plots(
        df,
        {"model": "m", "species": "xi", "pt_bins": [0.5, 10.0], "mass_column": "mass_xi", **metrics},
        tmp_path,
    )
    assert sorted(p.name for p in paths) == sorted([*(f"{name}.png" for name in PLOTS), "mass_sculpting.png"])
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in paths)


def test_plot_mass_sculpting_handles_zero_passed_background(cfg, make_sample, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg["species"]["xi"]["pt_bins"] = [0.5, 10.0]
    df = make_sample(cfg, signal_shift=1.0)
    df["score"] = df["label"] + 0.1 * df["pt"]
    metrics = compute_metrics(df, list(cfg["features"]), working_points=[0.8], mass_col="mass_xi")
    paths = write_plots(
        df,
        {"model": "m", "species": "xi", "pt_bins": [0.5, 10.0], "mass_column": "mass_xi", **metrics},
        tmp_path,
    )
    mass_plot = tmp_path / "mass_sculpting.png"
    assert mass_plot in paths
    assert mass_plot.read_bytes().startswith(b"\x89PNG")
