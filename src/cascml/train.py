"""XGBoost training per pT bin on prepared Parquet samples."""

import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from cascml.data import DataError, bin_dir_name, read_manifest, read_sample, uniform_from_id
from cascml.validate import SENTINEL_THRESHOLD, scores_path, write_scores


# Hash seed offset of the training-background limit (0-2 are used by the sample split, see cascml.data).
BKG_LIMIT_SEED_OFFSET = 3
# Model params keys read by cascml itself, never passed to XGBoost.
CASCML_PARAMS = ("max_bkg_per_signal",)


def limit_background(frame, max_per_signal, seed):
    """`frame` with its background thinned to at most max_per_signal x its signal, by a hash of cand_id.

    For the training folds only: fewer background candidates per signal make every tree split see more
    signal (as with the 4x of the ALICE analyses) and train faster. None: unchanged.
    """
    if max_per_signal is None:
        return frame
    signal = frame["label"].to_numpy() == 1
    n_sig, n_bkg = int(signal.sum()), int((~signal).sum())
    if n_bkg <= max_per_signal * n_sig:
        return frame
    keep = signal | (uniform_from_id(frame["cand_id"], seed + BKG_LIMIT_SEED_OFFSET) < max_per_signal * n_sig / n_bkg)
    return frame[keep]


def feature_matrix(frame, features):
    """Model input in manifest["features"] order, float32 (the O2 C++ side uses float)."""
    return frame[features].to_numpy(dtype=np.float32)


def sign_flipped(X, columns):
    """Copy of X with the sign of `columns` flipped together, as with the opposite magnetic field.

    The field direction flips the curvature of every track at once, so the signed DCAs change sign together;
    flipping them one by one would destroy their physical correlation (e.g. the Lambda daughters of a Xi-
    have opposite signs). Sentinels (|x| >= SENTINEL_THRESHOLD, e.g. 1000) are not values and are kept.
    """
    out = X.copy()
    part = out[:, columns]
    out[:, columns] = np.where(np.abs(part) < SENTINEL_THRESHOLD, -part, part)
    return out


def symmetrized(X, y, columns):
    """X and y with every candidate twice: as recorded and sign-flipped. No columns: unchanged.

    Both classes are doubled, so n_bkg / n_sig (scale_pos_weight auto) does not change.
    """
    if not columns:
        return X, y
    return np.concatenate([X, sign_flipped(X, columns)]), np.concatenate([y, y])


def flip_asymmetry(model, X, columns):
    """Mean and maximum |score(x) - score(flipped x)|: 0 for a model blind to the field direction."""
    diff = np.abs(model.predict_proba(X)[:, 1] - model.predict_proba(sign_flipped(X, columns))[:, 1])
    return {"mean": float(diff.mean()), "max": float(diff.max())}


def resolve_params(params, y_train):
    """XGBoost params for one pT bin; scale_pos_weight 'auto' becomes n_bkg / n_sig of y_train."""
    resolved = dict(params)
    if resolved.get("scale_pos_weight") == "auto":
        n_sig = int((y_train == 1).sum())
        if n_sig == 0:
            raise DataError("scale_pos_weight: auto needs signal in the training folds")
        resolved["scale_pos_weight"] = (len(y_train) - n_sig) / n_sig
    return resolved


def trim_and_save(clf, path):
    """Save only the trees up to best_iteration; return the number of rounds trained before trimming.

    After early stopping the booster keeps early_stopping_rounds extra trees and only notes best_iteration.
    XGBClassifier honours that note, a plain Booster (and onnxmltools on a Booster) does not, so the same
    file would give two different models. A trimmed file has one meaning for every reader.
    """
    booster = clf.get_booster()
    n_rounds_trained = booster.num_boosted_rounds()
    best_iteration = getattr(clf, "best_iteration", None)
    if best_iteration is not None:
        booster = booster[: best_iteration + 1]
    booster.save_model(path)
    return n_rounds_trained


def train_species(species_dir, xgb_params, model_name, seed, params_file=None, sign_symmetric=()):
    """Train one XGBClassifier per pT bin and write models/<model>/scores.parquet.

    `sign_symmetric`: feature names whose sign is flipped together in an extra copy of the training and
    early-stopping candidates (sign_symmetry in the analysis config). The samples themselves are not changed.
    """
    species_dir = Path(species_dir)
    if not (species_dir / "manifest.json").is_file():
        raise DataError(f"no samples in {species_dir} (manifest.json is missing); run cascml prepare first")

    manifest = read_manifest(species_dir)
    features = manifest["features"]
    params = {"random_state": seed, **xgb_params}
    cascml_params = {key: params.pop(key, None) for key in CASCML_PARAMS}
    flip_columns = [features.index(name) for name in sign_symmetric]
    
    all_cand_ids = []
    all_scores = []
    bin_stats = []
    
    for entry in manifest["bins"]:
        df, _ = read_sample(entry["file"], manifest["sample_hash"])
        train = limit_background(df[df["fold"] > 0], cascml_params["max_bkg_per_signal"], seed)
        val = df[df["fold"] == 0]
        
        X_train, y_train = symmetrized(feature_matrix(train, features), train["label"].to_numpy(), flip_columns)
        X_val, y_val = symmetrized(feature_matrix(val, features), val["label"].to_numpy(), flip_columns)
        bin_params = resolve_params(params, y_train)

        clf = xgb.XGBClassifier(**bin_params)
        start = time.perf_counter()
        clf.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        train_time_s = time.perf_counter() - start

        bin_name = bin_dir_name(entry["pt_lo"], entry["pt_hi"])
        model_file = species_dir / "models" / model_name / bin_name / "model.ubj"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        best_iteration = getattr(clf, "best_iteration", None)
        n_rounds_trained = trim_and_save(clf, model_file)

        # Scores come from the saved file, i.e. from exactly the model that export will convert.
        model = xgb.XGBClassifier()
        model.load_model(model_file)
        scores = model.predict_proba(feature_matrix(df, features))[:, 1]
        all_cand_ids.append(df["cand_id"].to_numpy())
        all_scores.append(scores)
        bin_stats.append({
            "pt_lo": entry["pt_lo"],
            "pt_hi": entry["pt_hi"],
            "best_iteration": best_iteration,
            "n_rounds_trained": n_rounds_trained,
            "best_score": getattr(clf, "best_score", None),
            "scale_pos_weight": bin_params.get("scale_pos_weight"),
            # Training folds as trained on (after max_bkg_per_signal, before sign symmetrization).
            "n_train_signal": int((train["label"] == 1).sum()),
            "n_train_bkg": int((train["label"] == 0).sum()),
            "train_time_s": round(train_time_s, 3),
            "params_resolved": bin_params,
            # On fold 0 as recorded (not doubled); None without sign_symmetry.
            "flip_asymmetry_val": flip_asymmetry(model, feature_matrix(val, features), flip_columns)
            if flip_columns else None,
        })

    out_path = scores_path(species_dir, model_name)
    write_scores(
        out_path,
        np.concatenate(all_cand_ids),
        np.concatenate(all_scores),
        manifest["sample_hash"],
        model_name,
    )
    # Written last: its presence means training finished for every bin.
    meta = {
        "model": model_name,
        "family": "xgboost",
        "xgboost_version": xgb.__version__,
        "case": manifest["case"],
        "species": manifest["species"],
        "sample_hash": manifest["sample_hash"],
        "features": features,
        "pt_bins": manifest["pt_bins"],
        "seed": seed,
        "params_file": None if params_file is None else Path(params_file).name,
        "params": params,
        "max_bkg_per_signal": cascml_params["max_bkg_per_signal"],
        "sign_symmetric": list(sign_symmetric),
        "bins": bin_stats,
    }
    out_path.with_name("train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_path, bin_stats