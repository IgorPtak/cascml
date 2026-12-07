"""Score thresholds for the physics analysis, next to the ONNX files they belong to.

cascademlselection in O2Physics only computes the scores (it has no cut), so the analysis task needs the
thresholds from a separate file. MachineLearningHEP keeps them by hand as probcutoptimal in its database;
here they are taken from the optimum of `cascml significance` and written with the checksums of the ONNX
files that produced the scores, so a threshold can never be used with another model.
"""

import json
from pathlib import Path

from cascml.data import read_manifest

# Manifest keys with the cuts the analysis must repeat before the score threshold.
PRESELECTION_KEYS = ("tree_creator_cuts", "preselection", "competing_mass_veto")
from cascml.export import sha256
from cascml.significance import significance_path
from cascml.validate import ValidationError

THRESHOLDS_FILE = "thresholds.json"
RULE = "keep a candidate of pT bin [pt_lo, pt_hi) if score >= threshold"


def _read_json(path, command):
    if not path.is_file():
        raise ValidationError(f"{path} does not exist; run {command} first")
    return json.loads(path.read_text())


def check_onnx_files(onnx_dir, export_meta):
    """The ONNX files on disk must be the ones recorded by cascml export."""
    for record in export_meta["bins"]:
        path = Path(onnx_dir) / record["file"]
        if not path.is_file():
            raise ValidationError(f"{path} is missing; run cascml export again")
        if sha256(path) != record["sha256"]:
            raise ValidationError(f"{path} changed after cascml export (SHA-256 differs); run cascml export again")


def thresholds_for_model(species_dir, model_name, name, onnx_dir_name):
    """Thresholds at the maximum expected significance on the applied file `name`; write thresholds.json.

    Return (path of the file, document).
    """
    species_dir = Path(species_dir)
    onnx_dir = species_dir / "models" / model_name / onnx_dir_name
    sig = _read_json(significance_path(species_dir, model_name, name), f"cascml significance --name {name}")
    export_meta = _read_json(onnx_dir / "export_meta.json", "cascml export")
    check_onnx_files(onnx_dir, export_meta)

    if sig["sample_hash"] != export_meta["sample_hash"]:
        raise ValidationError(
            f"the significance ({sig['sample_hash']}) and the ONNX files ({export_meta['sample_hash']}) come from "
            "different samples; run cascml apply and cascml significance again"
        )
    if sig.get("onnx_sha256") != [b["sha256"] for b in export_meta["bins"]]:
        raise ValidationError(
            f"the scores of '{name}' were not computed with the current ONNX files; "
            f"run cascml apply --name {name} and cascml significance --name {name} again"
        )
    edges = sig["pt_bins"]
    if [[b["pt_lo"], b["pt_hi"]] for b in export_meta["bins"]] != [list(p) for p in zip(edges, edges[1:])]:
        raise ValidationError("pT bins of the significance and of the ONNX files differ")
    if "test" not in sig:
        raise ValidationError(
            f"the significance of '{name}' chose its thresholds on the test part (older cascml); "
            f"run cascml apply --name {name} and cascml significance --name {name} again"
        )
    best = {r["pt_bin"]: r for r in sig["best"]}
    test = {r["pt_bin"]: r for r in sig["test"]}
    if sorted(best) != list(range(len(edges) - 1)):
        raise ValidationError(f"the significance has no optimum in pT bins {sorted(set(range(len(edges) - 1)) - set(best))}")

    no_signal = {b: round(r["signal_ref"]) for b, r in best.items() if not r["signal_ref"] > 0}
    if no_signal:
        raise ValidationError(
            f"pT bins {sorted(no_signal)}: the signal measured at the reference cut (validation part) is not positive "
            f"(N_ref {list(no_signal.values())}), so the expected significance and its optimum are meaningless there"
        )

    bins = []
    for b, record in enumerate(export_meta["bins"]):
        r, t = best[b], test[b]
        bins.append({
            "pt_lo": record["pt_lo"],
            "pt_hi": record["pt_hi"],
            "onnx_file": record["file"],
            "sha256": record["sha256"],
            "threshold": r["threshold"],  # chosen on the validation part
            # Measured at that threshold on the test part (MC fold -1, real-data test part):
            "mc_signal_efficiency": t["eff_signal"],
            "mc_signal_efficiency_err": t["eff_signal_err"],
            "signal_expected": t["signal_expected"],
            "bkg_expected": t["bkg"],
            "significance_expected": t["significance_expected"],
            "significance_measured": t["significance_measured"],
            "at_grid_edge": r["at_grid_edge"],
        })
    manifest = read_manifest(species_dir)
    doc = {
        "model": model_name,
        "case": sig["case"],
        "species": sig["species"],
        "sample_hash": sig["sample_hash"],
        "rule": RULE,
        # Cuts to apply before the score threshold, as in the training samples: the tree creator cuts, the
        # preselection (None: none) and the competing-mass veto (None: no veto).
        **{key: manifest.get(key) for key in PRESELECTION_KEYS},
        "score": export_meta["signal_output"],
        "chosen_by": {
            "method": "maximum of the expected S/sqrt(S+B) on the validation part, cascml significance; "
                      "efficiency and significance measured on the test part",
            "applied": name,
            "input_files": sig["input_files"],
            "settings": sig["settings"],
        },
        "pt_bins": edges,
        "thresholds": [b["threshold"] for b in bins],
        "bins": bins,
    }
    out = onnx_dir / THRESHOLDS_FILE
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return out, doc
