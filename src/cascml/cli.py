"""Command-line entry point and configuration validation for cascml."""

import argparse
import sys
from pathlib import Path

import yaml

from cascml.data import (
    BKG_SOURCES,
    SAMPLE_COLUMNS_EXTRA,
    DataError,
    list_trees,
    prepare_species,
    resolve_inputs,
    write_samples,
)
from cascml.apply import apply_model
from cascml.export import ExportError, export_species
from cascml.significance import significance_for_model
from cascml.thresholds import thresholds_for_model
from cascml.validate import AUC_CI_METHODS, ValidationError, validate_model
from cascml.train import train_species


class ConfigError(Exception):
    """Raised when the analysis or model configuration is invalid."""


# Order and names must match enum InputFeaturesCasc
# in O2Physics/PWGLF/Utils/CascadeMlResponse.h 
O2_FEATURES = (
    "cascradius",
    "v0radius",
    "casccosPA",
    "v0cosPA",
    "dcapostopv",
    "dcanegtopv",
    "dcabachtopv",
    "dcacascdaughters",
    "dcaV0daughters",
    "dcav0topv",
    "bachBaryonCosPA",
    "bachBaryonDCAxyToPV",
)

ALLOWED_TRANSFORMS = {"cos"}

TOP_LEVEL_KEYS = {
    "case",
    "input",
    "features",
    "meta_columns",
    "species",
    "classes",
    "tree_creator_cuts",
    "split",
    "guards",
    "validation",
    "export",
}

# Optional keys: may be absent from the analysis config.
OPTIONAL_TOP_LEVEL_KEYS = {"model_params", "sign_symmetry", "significance"}
DEFAULT_MODEL_PARAMS = "model_params.yml"
# Keys allowed in species.<name> and in split; a misspelt optional key (e.g. event_colum) would otherwise be
# ignored without a word and silently change the samples.
SPECIES_KEYS = {
    "mass_window_bit", "signal_flags", "split_by_charge", "pt_bins", "bkg_fraction", "sidebands", "competing_mass_veto",
    "preselection",
}
SPLIT_KEYS = {"test_size", "n_folds", "random_state", "event_column"}


def load_yaml(path):
    """Load a YAML file into a dict, raising ConfigError on problems."""
    path = Path(path) 
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def validate_analysis(cfg):
    """Check the analysis config; raise ConfigError on the first problem."""
    if _contains_key(cfg, "mask_values"):
        raise ConfigError(
            "'mask_values' is forbidden: O2 passes raw sentinel values to the model, "
            "so replacing them with NaN in training breaks inference"
        )
    unknown = set(cfg) - TOP_LEVEL_KEYS - OPTIONAL_TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(f"unknown top-level keys: {sorted(unknown)}")
    missing = TOP_LEVEL_KEYS - set(cfg)
    if missing:
        raise ConfigError(f"missing top-level keys: {sorted(missing)}")
    
    model_params = cfg.get("model_params")
    if model_params is not None and (not isinstance(model_params, str) or not model_params.strip()):
        raise ConfigError("'model_params' must be a path to a YAML file (relative to the analysis config)")

    features = cfg["features"]
    if not isinstance(features, dict) or not features:
        raise ConfigError("'features' must be a non-empty mapping")
    for name, spec in features.items():
        if name not in O2_FEATURES:
            raise ConfigError(
                f"feature '{name}' is not in InputFeaturesCasc; allowed: {list(O2_FEATURES)}"
            )

        if not isinstance(spec, dict) or "column" not in spec:
            raise ConfigError(f"feature '{name}' must be a mapping with a 'column' key")
        
        transform = spec.get("transform")
        if transform is not None and transform not in ALLOWED_TRANSFORMS:
            raise ConfigError(
                f"feature '{name}': unknown transform '{transform}'; "
                f"allowed: {sorted(ALLOWED_TRANSFORMS)}"
            )

    _validate_sign_symmetry(cfg)
    significance = cfg.get("significance", {})
    if not isinstance(significance, dict) or not set(significance) <= {"ref_signal_eff"}:
        raise ConfigError("significance may only contain ref_signal_eff")
    if "ref_signal_eff" in significance:
        _require_fraction(significance["ref_signal_eff"], "significance.ref_signal_eff")

    meta_columns = cfg["meta_columns"]
    if not isinstance(meta_columns, dict):
        raise ConfigError("'meta_columns' must be a mapping (may be empty: {})")
    reserved = set(features) | set(SAMPLE_COLUMNS_EXTRA) | {"pt_bin"}
    for name, spec in meta_columns.items():
        if name in reserved:
            raise ConfigError(f"meta column '{name}' clashes with a feature or a sample column")
        if not isinstance(spec, dict) or set(spec) != {"column"}:
            raise ConfigError(f"meta column '{name}' must be a mapping with only a 'column' key")

    species = cfg["species"]
    if not isinstance(species, dict) or not species: 
        raise ConfigError("'species' must be a non-empty mapping")
    for sp_name, sp in species.items():
        if not isinstance(sp, dict):
            raise ConfigError(f"species '{sp_name}' must be a mapping")
        unknown = set(sp) - SPECIES_KEYS
        if unknown:
            raise ConfigError(f"species '{sp_name}': unknown keys {sorted(unknown)}; allowed: {sorted(SPECIES_KEYS)}")
        bit = sp.get("mass_window_bit")
        if isinstance(bit, bool) or bit not in (0, 1):
            raise ConfigError(f"species '{sp_name}': mass_window_bit must be 0 (Xi) or 1 (Omega)")
    
        bins = sp.get("pt_bins")
        if not isinstance(bins, list) or len(bins) < 2:
            raise ConfigError(f"species '{sp_name}': pt_bins must be a list of at least 2 edges")
        if not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bins):
            raise ConfigError(f"species '{sp_name}': pt_bins must contain only numbers")
        if bins[0] < 0 or not all(a < b for a, b in zip(bins, bins[1:])):
            raise ConfigError(f"species '{sp_name}': pt_bins must be non-negative and strictly increasing, got {bins}")

        flags = sp.get("signal_flags")
        if not isinstance(flags, dict) or set(flags) != {"minus", "plus"}:
            raise ConfigError(f"species '{sp_name}': signal_flags must map exactly 'minus' and 'plus' to MC flag columns")
        if not isinstance(sp.get("split_by_charge"), bool):
            raise ConfigError(f"species '{sp_name}': split_by_charge must be true or false")
        if sp["split_by_charge"]:
            raise ConfigError(f"species '{sp_name}': split_by_charge: true is not implemented yet; use false")
        fraction = sp.get("bkg_fraction", 1.0)
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
            raise ConfigError(f"species '{sp_name}': bkg_fraction must be a number in (0, 1], got {fraction!r}")
        _validate_veto(cfg, sp_name, sp)
        _validate_preselection(sp_name, sp)

    classes = cfg["classes"]
    if not isinstance(classes, list) or [c.get("name") for c in classes if isinstance(c, dict)] != ["bkg", "signal"]:
        raise ConfigError("classes must be exactly [bkg, signal] in this order (index 1 = signal in ONNX output)")
    if classes[1].get("source") != "mc":
        raise ConfigError(f"class 'signal': only source 'mc' is implemented, got {classes[1].get('source')!r}")
    bkg_source = classes[0].get("source")
    if bkg_source not in BKG_SOURCES:
        raise ConfigError(f"class 'bkg': source must be one of {', '.join(BKG_SOURCES)}, got {bkg_source!r}")
    _validate_bkg_source(cfg, bkg_source)

    unknown = set(cfg["split"]) - SPLIT_KEYS
    if unknown:
        raise ConfigError(f"split: unknown keys {sorted(unknown)}; allowed: {sorted(SPLIT_KEYS)}")
    _require_fraction(cfg["split"].get("test_size"), "split.test_size")
    n_folds = cfg["split"].get("n_folds")
    _require_positive_int(n_folds, "split.n_folds")
    if n_folds < 2:
        raise ConfigError("split.n_folds must be at least 2 (one fold is used for validation)")
    event_column = cfg["split"].get("event_column")
    if event_column is not None and (not isinstance(event_column, str) or not event_column.strip()):
        raise ConfigError("split.event_column must be the tree column whose runs mark a collision, e.g. fCentrality")
    _require_positive_int(cfg["guards"].get("min_signal_train"), "guards.min_signal_train")
    _require_positive_int(cfg["guards"].get("min_signal_test"), "guards.min_signal_test")

    onnx_dir = (cfg["export"] or {}).get("onnx_dir_name")
    if not isinstance(onnx_dir, str) or not onnx_dir or "/" in onnx_dir or onnx_dir in (".", ".."):
        raise ConfigError(f"export.onnx_dir_name must be a plain directory name, got {onnx_dir!r}")

    validation = cfg["validation"]
    bootstrap = validation.get("bootstrap") or {}
    if "ci" in bootstrap:
        raise ConfigError("validation.bootstrap.ci was moved to validation.auc_ci.level")
    auc_ci = validation.get("auc_ci")
    if not isinstance(auc_ci, dict) or auc_ci.get("method") not in AUC_CI_METHODS:
        raise ConfigError(f"validation.auc_ci.method must be one of {', '.join(AUC_CI_METHODS)}")
    _require_fraction(auc_ci.get("level"), "validation.auc_ci.level")
    if auc_ci["method"] == "bootstrap":
        _require_positive_int(bootstrap.get("n"), "validation.bootstrap.n")
    for wp in cfg["validation"].get("working_points", []):
        _require_fraction(wp, "validation.working_points")
            

def _validate_sign_symmetry(cfg):
    """Optional sign_symmetry: {features: [distinct model features whose sign is flipped together]}."""
    if "sign_symmetry" not in cfg:
        return
    sym = cfg["sign_symmetry"]
    if not isinstance(sym, dict) or set(sym) != {"features"}:
        raise ConfigError("sign_symmetry must map exactly 'features'")
    names = sym["features"]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ConfigError("sign_symmetry.features must be a non-empty list of distinct feature names")
    unknown = [n for n in names if n not in cfg["features"]]
    if unknown:
        raise ConfigError(f"sign_symmetry.features {unknown} are not model features")


def sign_symmetric_features(cfg):
    """Features flipped together in training (empty without sign_symmetry)."""
    return list((cfg.get("sign_symmetry") or {}).get("features", []))


def _validate_preselection(sp_name, sp):
    """Optional preselection: a list of cuts {column: <tree column>, min / max / abs_max: number}."""
    cuts = sp.get("preselection", [])
    where = f"species '{sp_name}': preselection"
    if not isinstance(cuts, list):
        raise ConfigError(f"{where} must be a list of cuts")
    for cut in cuts:
        if not isinstance(cut, dict) or not isinstance(cut.get("column"), str) or not cut["column"]:
            raise ConfigError(f"{where}: every cut needs a tree column name ('column'), got {cut!r}")
        bounds = set(cut) - {"column"}
        if not bounds or not bounds <= {"min", "max", "abs_max"}:
            raise ConfigError(f"{where}: cut on {cut['column']} needs bounds from min, max, abs_max, got {sorted(bounds)}")
        if any(isinstance(cut[k], bool) or not isinstance(cut[k], (int, float)) for k in bounds):
            raise ConfigError(f"{where}: bounds of the cut on {cut['column']} must be numbers")
        if "abs_max" in cut and cut["abs_max"] < 0:
            raise ConfigError(f"{where}: abs_max of the cut on {cut['column']} must be >= 0")
        if "min" in cut and "max" in cut and cut["min"] > cut["max"]:
            raise ConfigError(f"{where}: cut on {cut['column']} has min > max")


def _validate_veto(cfg, sp_name, sp):
    """Optional competing_mass_veto: {mass_column (a meta column), pdg_mass, half_width > 0}."""
    if "competing_mass_veto" not in sp:
        return
    veto = sp["competing_mass_veto"]
    where = f"species '{sp_name}': competing_mass_veto"
    if not isinstance(veto, dict) or set(veto) != {"mass_column", "pdg_mass", "half_width"}:
        raise ConfigError(f"{where} must map exactly mass_column, pdg_mass, half_width")
    if veto["mass_column"] not in cfg["meta_columns"]:
        raise ConfigError(f"{where}.mass_column {veto['mass_column']!r} is not a meta column")
    if veto["mass_column"] == (sp.get("sidebands") or {}).get("mass_column"):
        raise ConfigError(f"{where} uses the species' own mass {veto['mass_column']!r}; it must be the competing one")
    numbers = [veto["pdg_mass"], veto["half_width"]]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in numbers):
        raise ConfigError(f"{where} pdg_mass and half_width must be numbers")
    if veto["half_width"] <= 0:
        raise ConfigError(f"{where}.half_width must be positive, got {veto['half_width']}")


def _validate_bkg_source(cfg, bkg_source):
    """input.data_files and species sidebands are required with background from data, forbidden with MC."""
    data_files = cfg["input"].get("data_files")
    if bkg_source == "mc":
        if data_files is not None:
            raise ConfigError("input.data_files is used only with class 'bkg' source 'data_sidebands'")
        for sp_name, sp in cfg["species"].items():
            if "sidebands" in sp:
                raise ConfigError(f"species '{sp_name}': sidebands are used only with class 'bkg' source 'data_sidebands'")
        return
    if not isinstance(data_files, list) or not data_files:
        raise ConfigError("class 'bkg' source 'data_sidebands' needs input.data_files (real-data AO2D files)")
    for sp_name, sp in cfg["species"].items():
        sb = sp.get("sidebands")
        if not isinstance(sb, dict) or set(sb) != {"mass_column", "pdg_mass", "dm_min", "dm_max"}:
            raise ConfigError(
                f"species '{sp_name}': sidebands must map exactly mass_column, pdg_mass, dm_min, dm_max"
            )
        if sb["mass_column"] not in cfg["meta_columns"]:
            raise ConfigError(f"species '{sp_name}': sidebands.mass_column {sb['mass_column']!r} is not a meta column")
        numbers = [sb["pdg_mass"], sb["dm_min"], sb["dm_max"]]
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in numbers):
            raise ConfigError(f"species '{sp_name}': sidebands pdg_mass, dm_min, dm_max must be numbers")
        if not 0 <= sb["dm_min"] < sb["dm_max"]:
            raise ConfigError(f"species '{sp_name}': sidebands need 0 <= dm_min < dm_max, got {sb['dm_min']}, {sb['dm_max']}")


def model_params_for(params, species):
    """Return XGBoost hyperparameters for `species`: defaults overridden by per_species."""
    if not isinstance(params.get("default"), dict):
        raise ConfigError("model params: 'default' section is required")
    overrides = params.get("per_species", {}).get(species) or {}
    merged = {**params["default"], **overrides}
    spw = merged.get("scale_pos_weight")
    if spw is not None and spw != "auto":
        if isinstance(spw, bool) or not isinstance(spw, (int, float)) or spw <= 0:
            raise ConfigError(f"model params for {species}: scale_pos_weight must be 'auto' or a positive number")
    limit = merged.get("max_bkg_per_signal")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0):
        raise ConfigError(f"model params for {species}: max_bkg_per_signal must be a positive number")
    return merged


def model_params_path(args, cfg):
    """Model params file for `cascml train`: -p from the command line, else the config's model_params,
    else model_params.yml; config-relative paths are resolved against the analysis config directory."""
    if args.params:
        return Path(args.params).resolve()
    return (Path(args.config).resolve().parent / cfg.get("model_params", DEFAULT_MODEL_PARAMS)).resolve()


def run_prepare(args):
    """`cascml prepare`: validate the config, read AO2D files and write Parquet samples."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    if args.input:
        input_files = resolve_inputs(args.input, Path.cwd())
    else:
        input_files = resolve_inputs(cfg["input"]["files"], Path(args.config).parent)
    trees = list_trees(input_files, cfg["input"]["df_prefix"], cfg["input"]["tree"])
    data_files, data_trees = [], None
    if args.data_input:
        if cfg["input"].get("data_files") is None:
            raise ConfigError("--data-input needs class 'bkg' source 'data_sidebands' in the config")
        data_files = resolve_inputs(args.data_input, Path.cwd())
    elif cfg["input"].get("data_files"):
        data_files = resolve_inputs(cfg["input"]["data_files"], Path(args.config).parent)
    if set(data_files) & set(input_files):
        raise ConfigError("the same file is given as MC input and as real-data input")
    if data_files:
        data_trees = list_trees(data_files, cfg["input"]["df_prefix"], cfg["input"]["tree"])
    samples = {sp_name: prepare_species(trees, cfg, sp_name, data_trees) for sp_name in cfg["species"]}
    output_root = _output_root(args)
    manifests = {
        sp_name: write_samples(df, cfg, sp_name, input_files, output_root, data_files)
        for sp_name, df in samples.items()
    }
    print(f"case: {cfg['case']}")
    print(f"input files ({len(input_files)}): {', '.join(str(f) for f in input_files)}")
    if data_files:
        print(f"real-data files, background from sidebands ({len(data_files)}): {', '.join(str(f) for f in data_files)}")
    print(f"trees: {len(trees)}")
    print(f"features ({len(cfg['features'])}): {', '.join(cfg['features'])}")
    for sp_name, sp in cfg["species"].items():
        print(f"species {sp_name}: pt_bins={sp['pt_bins']}, split_by_charge={sp['split_by_charge']}")
        df = samples[sp_name]
        edges = sp["pt_bins"]
        for b in range(len(edges) - 1):
            group = df[df["pt_bin"] == b]
            train, test = group[~group["is_test"]], group[group["is_test"]]
            print(
                f"  pT [{edges[b]}, {edges[b + 1]}): "
                f"train sig/bkg {int(train['label'].sum())}/{int((train['label'] == 0).sum())}, "
                f"test sig/bkg {int(test['label'].sum())}/{int((test['label'] == 0).sum())}"
            )
        print(f"  samples: {manifests[sp_name]}")
    return 0


def run_validate(args):
    """`cascml validate`: metrics of one model for every species, from its score files."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    output_root = _output_root(args)
    for sp_name in cfg["species"]:
        path, doc = validate_model(output_root / cfg["case"] / sp_name, args.model, cfg)
        print(f"species {sp_name}, model {args.model}: {path}")
        edges = doc["pt_bins"]
        for row in doc["auc_test"]:
            b = row["pt_bin"]
            print(
                f"  pT [{edges[b]}, {edges[b + 1]}): test AUC {row['auc']:.3f} "
                f"[{row['auc_lo']:.3f}, {row['auc_hi']:.3f}], "
                f"{row['n_signal']} signal / {row['n_bkg']} bkg"
            )
        print(f"  plots: {path.parent / 'plots'}")
    return 0


def run_train(args):
    """`cascml train`: train XGBoost per species and pT bin and write scores.parquet."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    params_path = model_params_path(args, cfg)
    params_cfg = load_yaml(params_path)
    print(f"model params: {params_path}")
    output_root = _output_root(args)
    seed = cfg["split"]["random_state"]
    for sp_name in cfg["species"]:
        xgb_params = model_params_for(params_cfg, sp_name)
        species_dir = output_root / cfg["case"] / sp_name
        out_path, stats = train_species(
            species_dir, xgb_params, args.model, seed, params_file=params_path,
            sign_symmetric=sign_symmetric_features(cfg),
        )
        print(f"species {sp_name}, model {args.model}: {out_path}")
        for s in stats:
            spw = s["scale_pos_weight"]
            spw_text = "default" if spw is None else f"{spw:.1f}"
            parts = [
                f"best_iter={s['best_iteration']}"
                if s["best_iteration"] is not None
                else f"rounds={s['n_rounds_trained']}"
            ]
            if s["best_score"] is not None:
                parts.append(f"val_auc={s['best_score']:.4f}")
            parts.append(f"n_sig={s['n_train_signal']}, n_bkg={s['n_train_bkg']}")
            parts.append(f"scale_pos_weight={spw_text}")
            if s["flip_asymmetry_val"] is not None:
                parts.append(f"sign-flip |dscore| mean={s['flip_asymmetry_val']['mean']:.4f}")
            print(f"  pT [{s['pt_lo']}, {s['pt_hi']}): {', '.join(parts)}")
    return 0


def run_export(args):
    """`cascml export`: ONNX files per species and pT bin, verified against the validated scores."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    output_root = _output_root(args)
    for sp_name in cfg["species"]:
        species_dir = output_root / cfg["case"] / sp_name
        records = export_species(
            species_dir, args.model, cfg["export"]["onnx_dir_name"], args.opset, cfg["split"]["random_state"]
        )
        print(f"species {sp_name}, model {args.model}: {species_dir / 'models' / args.model / cfg['export']['onnx_dir_name']}")
        for r in records:
            print(
                f"  {r['file']}: parity max |diff| {r['max_abs_diff']:.2g} on {r['n_parity']} candidates "
                f"({r['n_parity_sentinel']} with sentinels), {r['us_per_candidate_batch1']:.1f} us/candidate"
            )
    return 0


def run_apply(args):
    """`cascml apply`: score candidates of other AO2D files (e.g. real data) with an exported model."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    input_files = resolve_inputs(args.input, Path.cwd())
    trees = list_trees(input_files, cfg["input"]["df_prefix"], cfg["input"]["tree"])
    name = args.name or input_files[0].stem
    output_root = _output_root(args)
    for sp_name in cfg["species"]:
        species_dir = output_root / cfg["case"] / sp_name
        out, df = apply_model(trees, cfg, sp_name, species_dir, args.model, name, input_files)
        print(f"species {sp_name}, model {args.model}: {out}")
        edges = cfg["species"][sp_name]["pt_bins"]
        for b in range(len(edges) - 1):
            print(f"  pT [{edges[b]}, {edges[b + 1]}): {int((df['pt_bin'] == b).sum())} candidates scored")
    return 0


def run_significance(args):
    """`cascml significance`: expected significance vs score threshold on an applied real-data file."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    output_root = _output_root(args)
    for sp_name in cfg["species"]:
        path, doc = significance_for_model(output_root / cfg["case"] / sp_name, args.model, args.name, cfg)
        print(f"species {sp_name}, model {args.model}, data {args.name}: {path}")
        scale = doc["count_scale"]
        print(
            f"  threshold chosen on the validation part (counts x {scale['validation']:.3g}), "
            f"numbers from the test part (counts x {scale['test']:.3g})"
        )
        edges = doc["pt_bins"]
        test = {r["pt_bin"]: r for r in doc["test"]}
        for r in doc["best"]:
            b = r["pt_bin"]
            t = test[b]
            print(
                f"  pT [{edges[b]}, {edges[b + 1]}): window ±{r['peak_half_window'] * 1e3:.1f} MeV; "
                f"best score >= {r['threshold']:.4f} (validation: MC signal eff {r['eff_signal']:.3f}, "
                f"S/sqrt(S+B) {r['significance_expected']:.1f}); "
                f"test: MC signal eff {t['eff_signal']:.3f} ± {t['eff_signal_err']:.3f}, "
                f"S {t['signal_expected']:.0f}, B {t['bkg']:.0f} ± {t['bkg_err']:.0f}, "
                f"S/sqrt(S+B) {t['significance_expected']:.1f} (measured {t['significance_measured']:.1f})"
                + (" [maximum at the edge of the scan]" if r["at_grid_edge"] else "")
                + (" [no signal at the reference cut: expected significance meaningless]" if not r["signal_ref"] > 0 else "")
            )
    return 0


def run_thresholds(args):
    """`cascml thresholds`: score thresholds for the analysis from the significance optimum, next to the ONNX files."""
    cfg = load_yaml(args.config)
    validate_analysis(cfg)
    output_root = _output_root(args)
    for sp_name in cfg["species"]:
        species_dir = output_root / cfg["case"] / sp_name
        path, doc = thresholds_for_model(species_dir, args.model, args.name, cfg["export"]["onnx_dir_name"])
        print(f"species {sp_name}, model {args.model}, from {args.name}: {path}")
        for b in doc["bins"]:
            print(
                f"  pT [{b['pt_lo']}, {b['pt_hi']}): score >= {b['threshold']:.4f} "
                f"(MC signal eff {b['mc_signal_efficiency']:.3f}, S/sqrt(S+B) {b['significance_expected']:.1f}) "
                f"{b['onnx_file']}"
                + (" [maximum at the edge of the scan]" if b["at_grid_edge"] else "")
            )
    return 0


def _contains_key(obj, key):
    """Return True if `key` appears in any mapping nested anywhere in `obj`."""
    if isinstance(obj, dict):
        if key in obj:
            return True
        return any(_contains_key(value, key) for value in obj.values())
    if isinstance(obj, list):
        return any(_contains_key(item, key) for item in obj)
    return False


def _require_fraction(value, where):
    """Raise ConfigError unless `value` is a number strictly between 0 and 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        raise ConfigError(f"{where} must be a number in (0, 1), got {value!r}")


def _require_positive_int(value, where):
    """Raise ConfigError unless `value` is an integer > 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{where} must be a positive integer, got {value!r}")


def _output_root(args):
    """--output if given, else output/ next to the directory containing the config."""
    return Path(args.output) if args.output else Path(args.config).resolve().parent.parent / "output"


def main(argv=None):
    """Entry point for the `cascml` command."""
    parser = argparse.ArgumentParser(prog="cascml", description="Train BDT models for cascademlselection in O2.")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", required=True, help="analysis config (YAML)")
    common.add_argument(
        "--output",
        help="output root directory; default: output/ next to the directory containing the config",
    )

    prepare = commands.add_parser("prepare", parents=[common], help="build Parquet samples from AO2D files")
    prepare.add_argument(
        "--input", nargs="+", metavar="FILE",
        help="override input.files from the config (paths relative to the current directory)",
    )
    prepare.add_argument(
        "--data-input", nargs="+", metavar="FILE",
        help="override input.data_files (real data for the sideband background; relative to the current directory)",
    )
    prepare.set_defaults(func=run_prepare)

    validate = commands.add_parser("validate", parents=[common], help="compute validation metrics of one model")
    validate.add_argument(
        "--model", required=True,
        help="model name; scores are read from <output>/<case>/<species>/models/<model>/scores.parquet",
    )
    validate.set_defaults(func=run_validate)
    
    train = commands.add_parser("train", parents=[common], help="train XGBoost models on prepared samples")
    train.add_argument("--model", required=True, help="model name (saved under models/<model>/)")
    train.add_argument(
        "-p", "--params",
        help="model params YAML (default: the config's model_params key, else model_params.yml next to the config)",
    )
    train.set_defaults(func=run_train)

    export = commands.add_parser("export", parents=[common], help="export a trained model to ONNX for O2Physics")
    export.add_argument("--model", required=True, help="model name (read from models/<model>/)")
    export.add_argument("--opset", type=int, default=15, help="ONNX opset (default: 15)")
    export.set_defaults(func=run_export)

    apply = commands.add_parser(
        "apply", parents=[common], help="score candidates of other AO2D files (e.g. real data) with an exported model"
    )
    apply.add_argument("--model", required=True, help="model name (its ONNX files from cascml export are used)")
    apply.add_argument("--input", nargs="+", required=True, metavar="FILE", help="AO2D files with O2camlcandidates")
    apply.add_argument(
        "--name", help="name of the output file models/<model>/applied/<name>.parquet (default: first input file name)"
    )
    apply.set_defaults(func=run_apply)

    significance = commands.add_parser(
        "significance", parents=[common],
        help="expected significance vs score threshold on real data scored by cascml apply",
    )
    significance.add_argument("--model", required=True, help="model name")
    significance.add_argument(
        "--name", required=True, help="applied file name, models/<model>/applied/<name>.parquet (cascml apply --name)"
    )
    significance.set_defaults(func=run_significance)

    thresholds = commands.add_parser(
        "thresholds", parents=[common],
        help="write the score thresholds at the significance optimum next to the ONNX files",
    )
    thresholds.add_argument("--model", required=True, help="model name")
    thresholds.add_argument(
        "--name", required=True, help="applied file whose significance gives the thresholds (cascml significance --name)"
    )
    thresholds.set_defaults(func=run_thresholds)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, DataError, ValidationError, ExportError) as err:
        print(f"cascml: {err}", file=sys.stderr)
        return 1
