"""Expected significance S/sqrt(S+B) vs score threshold on real data, as do_significance in MachineLearningHEP.

MachineLearningHEP (optimiser.py: do_significance; optimization.py: calc_bkg, calc_signif):
- peak window: PDG mass +- 3 sigma, sigma from a Gaussian fit to the MC signal mass;
- B(t): a function fitted to the mass distribution of the real-data sidebands passing t, integrated in the window;
- S(t): expected signal yield x MC signal efficiency at t. MLHEP takes the yield from FONLL; for strange
  baryons there is none, so the yield is measured in the data at a loose reference cut:
  S(t) = N_ref x eff(t) / eff(t_ref), N_ref = (data in the window - B) at t_ref.
Counts are scaled to the whole real-data input.

The threshold is chosen on candidates that are neither trained on nor used for the final numbers: MC signal of
fold 0 and the validation part of the real data. The efficiency, signal, background and significance at the
chosen threshold are then measured on the test part (MC fold -1, real-data test part), as for every other
cascml metric: thresholds on validation, performance on test.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import curve_fit, minimize

from cascml.apply import APPLIED_META_KEY, applied_path
from cascml.data import FOLD_SEED_OFFSET, SOURCE_MC, uniform_from_id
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
# Default; the analysis config may set significance.ref_signal_eff. The loose 99% suits the Xi (B/S ~ 1-7 there); for the Omega
# B/S reaches ~80 at 99%, where a small mismatch of the background fit makes N_ref wrong or even negative.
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


def reference_signal(sig_score, d_mass, d_score, t_ref, sidebands, half, count_scale):
    """Signal measured in the data at the reference cut t_ref and the MC efficiency there: (n_ref, eff_ref, bkg_ref)."""
    eff_ref = float(np.mean(sig_score >= t_ref))
    ref = count_peak_and_bkg(d_mass[d_score >= t_ref], sidebands, half)
    return (ref["n_window"] - ref["bkg"]) * count_scale, eff_ref, ref["bkg"] * count_scale


def threshold_row(b, t, sig_score, d_mass, d_score, sidebands, half, n_ref, eff_ref, count_scale):
    """Efficiency, expected and measured signal, background and significance at score threshold t in pT bin b."""
    eff = float(np.mean(sig_score >= t))
    c = count_peak_and_bkg(d_mass[d_score >= t], sidebands, half)
    s_exp = n_ref * eff / eff_ref
    bkg = c["bkg"] * count_scale
    s_meas = (c["n_window"] - c["bkg"]) * count_scale
    # Relative error of B from the sideband statistics (exact for a flat background).
    bkg_err = bkg / np.sqrt(c["n_sidebands"]) if c["n_sidebands"] > 0 else 0.0
    return {
        "pt_bin": int(b),
        "threshold": float(t),
        "eff_signal": eff,
        "eff_signal_err": float(np.sqrt(eff * (1 - eff) / sig_score.size)),
        "n_mc_signal": int(sig_score.size),
        "signal_expected": s_exp,
        "signal_measured": s_meas,
        "signal_measured_err": float(np.sqrt(c["n_window"] + (bkg_err / count_scale) ** 2) * count_scale),
        "bkg": bkg,
        "bkg_err": float(bkg_err),
        "n_sidebands_passed": c["n_sidebands"],
        "significance_expected": float(s_exp / np.sqrt(s_exp + bkg)) if s_exp + bkg > 0 else 0.0,
        "significance_measured": float(s_meas / np.sqrt(c["n_window"] * count_scale)) if c["n_window"] else 0.0,
        "s_over_b": float(s_exp / bkg) if bkg > 0 else None,
    }


def fit_peaks(mc_signal, sidebands):
    """{pt_bin: (mean, sigma)} of the MC signal mass peak per pT bin."""
    mass_col = sidebands["mass_column"]
    return {b: fit_signal_peak(sig[mass_col], sidebands["pdg_mass"]) for b, sig in mc_signal.groupby("pt_bin", sort=True)}


def significance_scan(mc_signal, data, sidebands, count_scale, effs=EFF_GRID, ref_eff=REF_SIGNAL_EFF, peaks=None):
    """Expected and measured significance per pT bin vs score threshold.

    mc_signal: MC signal candidates (pt_bin, score, mass column) for the efficiency (and the peak width).
    data: real-data candidates (pt_bin, score, mass column) that may be used (not seen in training).
    count_scale: factor from `data` to the whole real-data input.
    peaks: {pt_bin: (mean, sigma)} of the signal peak; fitted to mc_signal when None.
    Return (curve, best): curve has every scanned threshold; best the threshold of maximal expected significance.
    """
    mass_col = sidebands["mass_column"]
    peaks = fit_peaks(mc_signal, sidebands) if peaks is None else peaks
    curve, best = [], []
    for b, sig in mc_signal.groupby("pt_bin", sort=True):
        d = data[data["pt_bin"] == b]
        mean, sigma = peaks[b]
        half = PEAK_NSIGMA * sigma
        sig_score = sig["score"].to_numpy()
        d_mass, d_score = d[mass_col].to_numpy(), d["score"].to_numpy()
        t_ref = float(signal_thresholds(sig_score, [ref_eff])[0])
        n_ref, eff_ref, bkg_ref = reference_signal(sig_score, d_mass, d_score, t_ref, sidebands, half, count_scale)
        rows = [
            {"target": float(target),
             **threshold_row(b, t, sig_score, d_mass, d_score, sidebands, half, n_ref, eff_ref, count_scale)}
            for target, t in zip(effs, signal_thresholds(sig_score, effs))
        ]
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
            "bkg_ref": bkg_ref,
            "at_grid_edge": bool(top["target"] in (float(effs[0]), float(effs[-1]))),
        })
    return pd.DataFrame(curve), pd.DataFrame(best)


def evaluate_at_thresholds(best, mc_signal, data, sidebands, count_scale):
    """The same quantities at the thresholds of `best` (chosen elsewhere), on other candidates: the test part.

    Nothing is chosen here: thresholds, reference cuts and peak windows all come from `best`. N_ref is measured
    again in `data`, so the expected significance uses only the test part.
    """
    mass_col = sidebands["mass_column"]
    rows = []
    for r in best.to_dict("records"):
        b = r["pt_bin"]
        sig = mc_signal[mc_signal["pt_bin"] == b]
        d = data[data["pt_bin"] == b]
        sig_score = sig["score"].to_numpy()
        d_mass, d_score = d[mass_col].to_numpy(), d["score"].to_numpy()
        half = r["peak_half_window"]
        n_ref, eff_ref, bkg_ref = reference_signal(
            sig_score, d_mass, d_score, r["ref_threshold"], sidebands, half, count_scale
        )
        row = threshold_row(b, r["threshold"], sig_score, d_mass, d_score, sidebands, half, n_ref, eff_ref, count_scale)
        rows.append({**row, "ref_eff_signal": eff_ref, "signal_ref": n_ref, "bkg_ref": bkg_ref})
    return pd.DataFrame(rows)


# Share of an applied file not used in training that is taken for the validation part.
INDEPENDENT_VALIDATION_FRACTION = 0.5


def load_applied(species_dir, model_name, name, mass_col, seed):
    """Validation and test parts of the applied real-data candidates, each with its factor to the whole input.

    Return {"validation": (frame, scale), "test": (frame, scale)}, meta.
    - The file was also the source of the training background: validation = in_validation (see
      apply.mark_training_candidates), test = test_part; the rest was trained on and is never used.
    - Otherwise every candidate is unseen: split in two halves by a hash of event_id, so that the candidates
      of one collision stay together (`seed`: split.random_state).
    """
    path = applied_path(species_dir, model_name, name)
    if not path.is_file():
        raise ValidationError(f"{path} does not exist; run cascml apply --name {name} first")
    schema = pq.read_schema(path)
    meta = json.loads(schema.metadata[APPLIED_META_KEY])
    if "event_id" not in schema.names:
        raise ValidationError(f"{path} was made by an older cascml (no event_id); run cascml apply again")
    if meta.get("training_overlap"):
        if "in_validation" not in schema.names:
            raise ValidationError(f"{path} has no validation part (made by an older cascml); run cascml apply again")
        data = pd.read_parquet(path, columns=["pt_bin", "score", mass_col, "test_part", "in_validation"])
        parts = {
            "validation": (data[data["in_validation"]], 1 / meta["validation_fraction"]),
            "test": (data[data["test_part"]], 1 / meta["test_size"]),
        }
    else:
        data = pd.read_parquet(path, columns=["pt_bin", "score", mass_col, "event_id"])
        val = uniform_from_id(data["event_id"].to_numpy(), seed + FOLD_SEED_OFFSET) < INDEPENDENT_VALIDATION_FRACTION
        parts = {
            "validation": (data[val], 1 / INDEPENDENT_VALIDATION_FRACTION),
            "test": (data[~val], 1 / (1 - INDEPENDENT_VALIDATION_FRACTION)),
        }
    return {k: (frame[["pt_bin", "score", mass_col]], scale) for k, (frame, scale) in parts.items()}, meta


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
    # MC signal never trained on: fold 0 chooses the thresholds, the test set (fold -1) measures them.
    mc = frame[(frame["label"] == 1) & (frame["source"] == SOURCE_MC)]
    mc_val, mc_test = mc[mc["fold"] == 0], mc[mc["fold"] == -1]
    parts, applied_meta = load_applied(species_dir, model_name, name, mass_col, cfg["split"]["random_state"])
    (data_val, scale_val), (data_test, scale_test) = parts["validation"], parts["test"]
    # Peak width from all untrained MC signal: a mass resolution, not tuned on the score.
    peaks = fit_peaks(mc[mc["fold"] <= 0], sidebands)
    ref_eff = (cfg.get("significance") or {}).get("ref_signal_eff", REF_SIGNAL_EFF)
    curve, best = significance_scan(mc_val, data_val, sidebands, scale_val, ref_eff=ref_eff, peaks=peaks)
    test = evaluate_at_thresholds(best, mc_test, data_test, sidebands, scale_test)
    doc = {
        "model": model_name,
        "case": manifest["case"],
        "species": species,
        "sample_hash": manifest["sample_hash"],
        "applied": name,
        "input_files": applied_meta["input_files"],
        "onnx_sha256": applied_meta["onnx_sha256"],  # ONNX files that produced the scores
        "pt_bins": manifest["pt_bins"],
        "chosen_on": "validation: MC signal fold 0, real-data validation part; 'test' holds the final numbers",
        "count_scale": {"validation": scale_val, "test": scale_test},
        "settings": {
            "peak_nsigma": PEAK_NSIGMA,
            "bkg_poly_degree": BKG_POLY_DEGREE,
            "mass_bin_width": MASS_BIN_WIDTH,
            "ref_signal_eff": ref_eff,
            "sidebands": sidebands,
        },
        "best": _records(best),
        "test": _records(test),
        "curve": _records(curve),
    }
    out = significance_path(species_dir, model_name, name)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    plot_significance(doc).savefig(out.with_suffix(".png"), dpi=120)
    plot_mass_at_thresholds(data_test, doc).savefig(out.with_name(f"{name}_mass.png"), dpi=120)
    return out, doc


def _records(table):
    """Rows as dicts with JSON-ready values (NaN -> None)."""
    return table.astype(object).where(table.notna(), None).to_dict(orient="records")
