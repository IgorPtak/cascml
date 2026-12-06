"""Validation plots of one model, drawn from the joined frame and the metrics document."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

NOMINAL_MASS = {"xi": 1.32171, "omega": 1.67245}
MASS_LABELS = {
    "xi": r"$M(\Lambda\pi)$ [GeV/$c^2$]",
    "omega": r"$M(\Lambda\mathrm{K})$ [GeV/$c^2$]",
}


def _bin_label(edges, b):
    return f"{edges[b]:g} ≤ $p_\\mathrm{{T}}$ < {edges[b + 1]:g} GeV/$c$"


def plot_roc(df, doc):
    """ROC on the test set, one curve per pT bin: background efficiency (log) vs signal efficiency."""
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    test = df[df["fold"] == -1]
    auc = {row["pt_bin"]: row for row in doc["auc_test"]}
    for b, group in test.groupby("pt_bin"):
        fpr, tpr, _ = roc_curve(group["label"], group["score"])
        a = auc[b]
        ax.plot(tpr, fpr, label=f"{_bin_label(doc['pt_bins'], b)}\nAUC {a['auc']:.3f} [{a['auc_lo']:.3f}, {a['auc_hi']:.3f}]")
    x = np.linspace(0.001, 1, 200)
    ax.plot(x, x, ls=":", color="grey", label="random classifier")
    ax.set(xlabel="signal efficiency", ylabel="background efficiency", yscale="log", xlim=(0, 1),
           title=f"{doc['model']}: ROC on test set")
    ax.legend(fontsize="small")
    return fig


def plot_score_train_test(df, doc, n_bins=50):
    """Score distributions per pT bin: training folds (filled) vs test set (points), signal and background."""
    edges = doc["pt_bins"]
    ks = {(row["pt_bin"], row["class"]): row for row in doc["ks_train_test"]}
    n = len(edges) - 1
    fig = Figure(figsize=(5 * n, 4.5), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    for b, ax in enumerate(axes):
        group = df[df["pt_bin"] == b]
        bins = np.linspace(group["score"].min(), group["score"].max(), n_bins + 1)
        centres = 0.5 * (bins[1:] + bins[:-1])
        for label, name, color in ((1, "signal", "tab:blue"), (0, "bkg", "tab:red")):
            cls = group[group["label"] == label]
            train = cls.loc[cls["fold"] >= 1, "score"]
            test = cls.loc[cls["fold"] == -1, "score"]
            ax.hist(train, bins=bins, density=True, histtype="stepfilled", alpha=0.3, color=color,
                    label=f"{name} train")
            counts, _ = np.histogram(test, bins=bins)
            norm = counts.sum() * np.diff(bins)
            p = ks[(b, name)]["p_value"]
            ax.errorbar(centres, counts / norm, yerr=np.sqrt(counts) / norm, fmt="o", ms=3, color=color,
                        label=f"{name} test (KS p = {p:.2g})")
        ax.set(xlabel="score", ylabel="normalised counts", yscale="log", title=_bin_label(edges, b))
        ax.legend(fontsize="small")
    return fig


def plot_efficiency_vs_threshold(df, doc):
    """Signal and background efficiency on the test set vs score threshold, with working points from fold 0."""
    edges = doc["pt_bins"]
    n = len(edges) - 1
    fig = Figure(figsize=(5 * n, 4.5), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    test = df[df["fold"] == -1]
    for b, ax in enumerate(axes):
        group = test[test["pt_bin"] == b]
        # roc_curve: thr decreasing, tpr/fpr = efficiency of score >= thr; thr[0] is an artificial +inf.
        fpr, tpr, thr = roc_curve(group["label"], group["score"])
        ax.plot(thr[1:], tpr[1:], color="tab:blue", label="signal")
        ax.plot(thr[1:], fpr[1:], color="tab:red", label="background")
        wps = [row for row in doc["working_points_test"] if row["pt_bin"] == b]
        for row, ls in zip(wps, ("--", "-.", ":", (0, (5, 5)))):
            ax.axvline(row["threshold"], ls=ls, color="black", lw=0.8,
                       label=f"{row['target']:.0%} on fold 0: test sig {row['eff_signal']:.1%}, bkg {row['eff_bkg']:.2%}")
        # Show only the range where something happens: from 99.5% signal efficiency to the highest score.
        lo = thr[min(np.searchsorted(tpr, 0.995), len(thr) - 1)]
        ax.set(xlabel="score threshold", ylabel="efficiency (test set)", yscale="log", title=_bin_label(edges, b),
               xlim=(lo, thr[1]))
        ax.legend(fontsize="x-small", loc="lower left")
    return fig


def plot_mass_sculpting(df, doc, n_bins=40):
    """Normalised background mass distributions per pT bin before and after working-point cuts."""
    edges = doc["pt_bins"]
    mass_col = doc["mass_column"]
    species = doc.get("species")
    n = len(edges) - 1
    fig = Figure(figsize=(5 * n, 5.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    test_bkg = df[(df["fold"] == -1) & (df["label"] == 0)]
    corr = {row["pt_bin"]: row for row in doc.get("mass_corr_test", [])}
    for b, ax in enumerate(axes):
        group = test_bkg[test_bkg["pt_bin"] == b]
        mass = group[mass_col].to_numpy(dtype=np.float64)
        finite = np.isfinite(mass)
        mass = mass[finite]
        scores = group["score"].to_numpy()[finite]
        if mass.size > 0 and mass.min() < mass.max():
            bins = np.linspace(mass.min(), mass.max(), n_bins + 1)
            ax.hist(mass, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color="grey",
                    label=f"all bkg (n={mass.size})")
            for row in [r for r in doc["mass_sculpting_test"] if r["pt_bin"] == b]:
                passed = mass[scores >= row["threshold"]]
                if passed.size == 0:
                    continue
                if row["p_value"] is not None:
                    label = f"{row['target']:.0%} WP (n={passed.size}, KS={row['ks_stat']:.3f}, p={row['p_value']:.2g})"
                else:
                    label = f"{row['target']:.0%} WP (n={passed.size})"
                ax.hist(passed, bins=bins, density=True, histtype="step", lw=1.5, label=label)
            if species in NOMINAL_MASS and bins[0] <= NOMINAL_MASS[species] <= bins[-1]:
                m0 = NOMINAL_MASS[species]
                ax.axvline(m0, ls=":", color="black", lw=1.0, label=f"PDG {species} ({m0:.4f})")
        title = _bin_label(edges, b)
        if b in corr and corr[b]["spearman_r"] is not None:
            title += f"\nSpearman r = {corr[b]['spearman_r']:+.3f} (p = {corr[b]['p_value']:.2g})"
        ax.set(xlabel=MASS_LABELS.get(species, mass_col), ylabel="normalised counts", title=title)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize="x-small", frameon=True)
    return fig


def plot_significance(doc):
    """Expected (line) and measured (points) significance vs MC signal efficiency per pT bin, with the best threshold."""
    edges = doc["pt_bins"]
    n = len(edges) - 1
    fig = Figure(figsize=(5 * n, 4.5), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    best = {row["pt_bin"]: row for row in doc["best"]}
    for b, ax in enumerate(axes):
        rows = [r for r in doc["curve"] if r["pt_bin"] == b]
        eff = [r["eff_signal"] for r in rows]
        ax.plot(eff, [r["significance_expected"] for r in rows], color="tab:blue",
                label=r"expected: $N_\mathrm{ref}\,\varepsilon/\varepsilon_\mathrm{ref}$ vs B fit")
        ax.plot(eff, [r["significance_measured"] for r in rows], ".", ms=3, color="black",
                label="measured: (window - B) / sqrt(window)")
        if b in best:
            r = best[b]
            ax.axvline(r["eff_signal"], ls=":", color="black", lw=0.8,
                       label=f"best: score ≥ {r['threshold']:.3f} (eff {r['eff_signal']:.1%})\n"
                             f"S {r['signal_expected']:.0f}, B {r['bkg']:.0f}"
                             + (f", S/B {r['s_over_b']:.1f}" if r["s_over_b"] is not None else ""))
        ax.set(xlabel="MC signal efficiency", ylabel=r"$S/\sqrt{S+B}$", title=_bin_label(edges, b))
        ax.legend(fontsize="x-small", loc="lower center")
    return fig


def plot_mass_at_thresholds(data, doc):
    """Real-data mass in the window +- dm_max per pT bin: at the reference cut and at the best threshold,
    with the background fitted to the sidebands; peak window and sidebands shaded."""
    from cascml.significance import count_peak_and_bkg, mass_histogram  # avoid an import cycle

    edges = doc["pt_bins"]
    sb = doc["settings"]["sidebands"]
    m0, mass_col = sb["pdg_mass"], sb["mass_column"]
    n = len(edges) - 1
    fig = Figure(figsize=(5 * n, 5.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    for b, ax in enumerate(axes):
        r = next(row for row in doc["best"] if row["pt_bin"] == b)
        d = data[data["pt_bin"] == b]
        half = r["peak_half_window"]
        for t, color, name in ((r["ref_threshold"], "grey", "reference"), (r["threshold"], "tab:blue", "best")):
            mass = d.loc[d["score"] >= t, mass_col].to_numpy()
            x, counts = mass_histogram(mass, sb)
            c = count_peak_and_bkg(mass, sb, half)
            s = (c["n_window"] - c["bkg"])
            ax.step(m0 + x, counts, where="mid", color=color,
                    label=f"{name}: score ≥ {t:.3f}, S {s:.0f}, B {c['bkg']:.0f} (this sample)")
            if c["coef"] is not None:
                ax.plot(m0 + x, np.polyval(c["coef"], x * 1e3), ls=":", color=color, lw=1)
        ax.axvspan(m0 - half, m0 + half, color="grey", alpha=0.15)
        for sign in (-1, 1):
            ax.axvspan(m0 + sign * sb["dm_min"], m0 + sign * sb["dm_max"], color="tab:red", alpha=0.07)
        ax.set(xlabel=MASS_LABELS.get(doc["species"], mass_col), ylabel=f"candidates / {doc['settings']['mass_bin_width'] * 1e3:g} MeV",
               yscale="log", title=_bin_label(edges, b))
        ax.legend(fontsize="x-small", loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return fig


PLOTS = {
    "roc": plot_roc,
    "score_train_test": plot_score_train_test,
    "efficiency_vs_threshold": plot_efficiency_vs_threshold,
}


def write_plots(df, doc, out_dir):
    """Draw all validation plots into out_dir as PNG; return the list of written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in PLOTS.items():
        path = out_dir / f"{name}.png"
        draw(df, doc).savefig(path, dpi=120)
        paths.append(path)
    if doc.get("mass_column") and doc["mass_column"] in df.columns and "mass_sculpting_test" in doc:
        path = out_dir / "mass_sculpting.png"
        plot_mass_sculpting(df, doc).savefig(path, dpi=120)
        paths.append(path)
    return paths
