"""Expected significance S/sqrt(S+B) vs score threshold on real data, as do_significance in MachineLearningHEP.

MachineLearningHEP (optimiser.py: do_significance; optimization.py: calc_bkg, calc_signif):
- peak window: PDG mass +- 3 sigma, sigma from a Gaussian fit to the MC signal mass;
- B(t): a function fitted to the mass distribution of the real-data sidebands passing t, integrated in the window;
- S(t): expected signal yield x MC signal efficiency at t. MLHEP takes the yield from FONLL; for strange
  baryons there is none, so the yield is measured in the data at a loose reference cut:
  S(t) = N_ref x eff(t) / eff(t_ref), N_ref = (data in the window - B) at t_ref.
Counts are scaled to the whole real-data input (1 / test_size when only the test part may be used).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import curve_fit, minimize

from cascml.apply import APPLIED_META_KEY, applied_path
from cascml.data import SOURCE_MC
from cascml.plots import plot_mass_at_thresholds, plot_significance
from cascml.validate import ValidationError, load_validation_frame

# Peak window half width in sigma of the Gaussian fit to the MC signal (MLHEP: 3 sigma).
PEAK_NSIGMA = 3.0
# Background function: polynomial in (m - pdg_mass). The sidebands (20-38 MeV) are too narrow to constrain a
# curvature, which a pol2 would extrapolate under the peak; MLHEP uses pol2 on much wider sidebands.
BKG_POLY_DEGREE = 1
# Invariant-mass histogram bin width [GeV] (MLHEP: bin_width 0.001).
MASS_BIN_WIDTH = 0.001
# Reference cut where the signal yield is measured: score threshold keeping this fraction of the MC signal.
REF_SIGNAL_EFF = 0.99
# MC signal efficiencies at which thresholds are scanned.
EFF_GRID = tuple(np.round(np.arange(0.50, 0.9951, 0.005), 3))


def _gauss(x, norm, mean, sigma):
    return norm * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def fit_signal_peak(mass, pdg_mass, half_range=0.010):
    """Mean and sigma of a Gaussian fitted to the MC signal mass histogram within pdg_mass +- half_range."""
    mass = np.asarray(mass, dtype=np.float64)
    edges = pdg_mass + np.arange(-half_range, half_range + 1e-9, MASS_BIN_WIDTH / 4)
    counts, _ = np.histogram(mass, edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    start = (counts.max(), pdg_mass, float(np.std(mass[np.abs(mass - pdg_mass) < half_range])))
    (_, mean, sigma), _ = curve_fit(_gauss, centres, counts, p0=start, sigma=np.sqrt(np.maximum(counts, 1)))
    return float(mean), abs(float(sigma))


def mass_histogram(mass, sidebands):
    """Counts of |m - pdg_mass| < dm_max in MASS_BIN_WIDTH bins; return (bin centres relative to pdg_mass, counts)."""
    n_half = int(round(sidebands["dm_max"] / MASS_BIN_WIDTH))
    edges = np.arange(-n_half, n_half + 1) * MASS_BIN_WIDTH
    counts, _ = np.histogram(np.asarray(mass, dtype=np.float64) - sidebands["pdg_mass"], edges)
    return 0.5 * (edges[1:] + edges[:-1]), counts


def sideband_bins(x, sidebands):
    """Bins (centres relative to pdg_mass) lying entirely inside the sidebands."""
    half = MASS_BIN_WIDTH / 2
    dx = np.abs(x)
    return (dx - half >= sidebands["dm_min"] - 1e-9) & (dx + half <= sidebands["dm_max"] + 1e-9)


def fit_background(x, counts, degree=BKG_POLY_DEGREE):
    """Polynomial (counts per bin vs x in MeV) fitted to binned counts by Poisson likelihood.

    Return the coefficients (numpy.polyval order) or None when there are no counts. A likelihood fit is
    unbiased with few counts per bin, where a chi2 fit (as ROOT's default) is not.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.sum() == 0:
        return None
    u = np.asarray(x) * 1e3  # MeV: coefficients of similar size
    start = np.polyfit(u, counts, degree)
    if np.any(np.polyval(start, u) <= 0):
        start = np.zeros(degree + 1)
        start[-1] = counts.mean()

    def nll(c):
        mu = np.polyval(c, u)
        if np.any(mu <= 0):
            return 1e30
        return float(np.sum(mu - counts * np.log(mu)))

    return minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000}).x


def bkg_in_window(coef, half_window):
    """Integral of the fitted background over |m - pdg_mass| < half_window, in candidates."""
    if coef is None:
        return 0.0
    integral = np.polyint(coef)
    w = half_window * 1e3
    return float((np.polyval(integral, w) - np.polyval(integral, -w)) / (MASS_BIN_WIDTH * 1e3))


def count_peak_and_bkg(mass, sidebands, half_window, degree=BKG_POLY_DEGREE):
    """Candidates in the peak window, background under it from the sideband fit, and sideband candidates.

    Return dict(n_window, bkg, n_sidebands, coef).
    """
    mass = np.asarray(mass, dtype=np.float64)
    x, counts = mass_histogram(mass, sidebands)
    side = sideband_bins(x, sidebands)
    coef = fit_background(x[side], counts[side], degree)
    return {
        "n_window": int(np.sum(np.abs(mass - sidebands["pdg_mass"]) < half_window)),
        "bkg": bkg_in_window(coef, half_window),
        "n_sidebands": int(counts[side].sum()),
        "coef": coef,
    }


def signal_thresholds(sig_score, effs):
    """Score threshold keeping at least each efficiency of the signal (same rule as the working points)."""
    s = np.sort(np.asarray(sig_score, dtype=np.float64))[::-1]
    k = np.ceil(np.asarray(effs) * s.size - 1e-9).astype(int)
    return s[np.clip(k, 1, s.size) - 1]


def significance_scan(mc_signal, data, sidebands, count_scale, effs=EFF_GRID, ref_eff=REF_SIGNAL_EFF):
    """Expected and measured significance per pT bin vs score threshold.

    mc_signal: MC signal candidates (pt_bin, score, mass column) for the efficiency and the peak width.
    data: real-data candidates (pt_bin, score, mass column) that may be used (not seen in training).
    count_scale: factor from `data` to the whole real-data input (1 / test_size for the test part).
    Return (curve, best): curve has every scanned threshold; best the threshold of maximal expected significance.
    """
    mass_col = sidebands["mass_column"]
    curve, best = [], []
    for b, sig in mc_signal.groupby("pt_bin", sort=True):
        d = data[data["pt_bin"] == b]
        mean, sigma = fit_signal_peak(sig[mass_col], sidebands["pdg_mass"])
        half = PEAK_NSIGMA * sigma
        sig_score = sig["score"].to_numpy()
        t_ref = float(signal_thresholds(sig_score, [ref_eff])[0])
        eff_ref = float(np.mean(sig_score >= t_ref))
        d_score = d["score"].to_numpy()
        ref = count_peak_and_bkg(d[mass_col].to_numpy()[d_score >= t_ref], sidebands, half)
        n_ref = (ref["n_window"] - ref["bkg"]) * count_scale
        rows = []
        for target, t in zip(effs, signal_thresholds(sig_score, effs)):
            eff = float(np.mean(sig_score >= t))
            c = count_peak_and_bkg(d[mass_col].to_numpy()[d_score >= t], sidebands, half)
            s_exp = n_ref * eff / eff_ref
            bkg = c["bkg"] * count_scale
            s_meas = (c["n_window"] - c["bkg"]) * count_scale
            # Relative error of B from the sideband statistics (exact for a flat background).
            bkg_err = bkg / np.sqrt(c["n_sidebands"]) if c["n_sidebands"] > 0 else 0.0
            rows.append({
                "pt_bin": int(b),
                "target": float(target),
                "threshold": float(t),
                "eff_signal": eff,
                "signal_expected": s_exp,
                "signal_measured": s_meas,
                "signal_measured_err": float(np.sqrt(c["n_window"] + (bkg_err / count_scale) ** 2) * count_scale),
                "bkg": bkg,
                "bkg_err": float(bkg_err),
                "n_sidebands_passed": c["n_sidebands"],
                "significance_expected": float(s_exp / np.sqrt(s_exp + bkg)) if s_exp + bkg > 0 else 0.0,
                "significance_measured": float(s_meas / np.sqrt(c["n_window"] * count_scale)) if c["n_window"] else 0.0,
                "s_over_b": float(s_exp / bkg) if bkg > 0 else None,
            })
        curve.extend(rows)
        top = max(rows, key=lambda r: r["significance_expected"])
        best.append({
            **top,
            "peak_mean": mean,
            "peak_sigma": sigma,
            "peak_half_window": half,
            "ref_threshold": t_ref,
            "ref_eff_signal": eff_ref,
            "signal_ref": n_ref,
            "bkg_ref": ref["bkg"] * count_scale,
            "at_grid_edge": bool(top["target"] in (float(effs[0]), float(effs[-1]))),
        })
    return pd.DataFrame(curve), pd.DataFrame(best)


def load_applied(species_dir, model_name, name, mass_col):
    """Applied real-data candidates that may be used for the significance, and the factor to the whole input.

    When the file was also the source of the training background, only its test part is used (a random
    test_size share at every mass) and counts are scaled by 1 / test_size.
    """
    path = applied_path(species_dir, model_name, name)
    if not path.is_file():
        raise ValidationError(f"{path} does not exist; run cascml apply --name {name} first")
    meta = json.loads(pq.read_schema(path).metadata[APPLIED_META_KEY])
    columns = ["pt_bin", "score", mass_col] + (["test_part"] if meta.get("training_overlap") else [])
    data = pd.read_parquet(path, columns=columns)
    if meta.get("training_overlap"):
        return data[data["test_part"]].drop(columns="test_part"), 1 / meta["test_size"], meta
    return data, 1.0, meta


def significance_path(species_dir, model_name, name):
    return applied_path(species_dir, model_name, name).with_name(f"{name}_significance.json")


def significance_for_model(species_dir, model_name, name, cfg):
    """Significance scan of one model on the applied real-data file `name`; write JSON and plots.

    Return (path of the JSON, document).
    """
    species_dir = Path(species_dir)
    frame, manifest, _ = load_validation_frame(species_dir, model_name)
    species = manifest["species"]
    sidebands = cfg["species"][species].get("sidebands")
    if sidebands is None:
        raise ValidationError(f"species '{species}': the significance needs species.{species}.sidebands in the config")
    mass_col = sidebands["mass_column"]
    # MC signal of the test set: never seen in training, so its efficiency is unbiased.
    mc_signal = frame[(frame["label"] == 1) & (frame["fold"] == -1) & (frame["source"] == SOURCE_MC)]
    data, count_scale, applied_meta = load_applied(species_dir, model_name, name, mass_col)
    curve, best = significance_scan(mc_signal, data, sidebands, count_scale)
    doc = {
        "model": model_name,
        "case": manifest["case"],
        "species": species,
        "sample_hash": manifest["sample_hash"],
        "applied": name,
        "input_files": applied_meta["input_files"],
        "onnx_sha256": applied_meta["onnx_sha256"],  # ONNX files that produced the scores
        "pt_bins": manifest["pt_bins"],
        "count_scale": count_scale,
        "settings": {
            "peak_nsigma": PEAK_NSIGMA,
            "bkg_poly_degree": BKG_POLY_DEGREE,
            "mass_bin_width": MASS_BIN_WIDTH,
            "ref_signal_eff": REF_SIGNAL_EFF,
            "sidebands": sidebands,
        },
        "best": _records(best),
        "curve": _records(curve),
    }
    out = significance_path(species_dir, model_name, name)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    plot_significance(doc).savefig(out.with_suffix(".png"), dpi=120)
    plot_mass_at_thresholds(data, doc).savefig(out.with_name(f"{name}_mass.png"), dpi=120)
    return out, doc


def _records(table):
    """Rows as dicts with JSON-ready values (NaN -> None)."""
    return table.astype(object).where(table.notna(), None).to_dict(orient="records")
