"""Evaluate fold-specific ClinicalBERT attention embeddings with D5 nested CV.

Protocol:
- Outer folds: `data/folds.csv` (frozen).
- Inner folds: patient-grouped 3-fold on outer_train, seed 42+outer_fold.
- Optuna TPE 50 trials per (variant, stage, model, outer_fold); AUPRC objective.
- Threshold per-fold from inner-CV F1 sweep on best_trial pooled inner-val.
- Variant selection (mean_mean vs full_attention) per (outer_fold, stage, model)
  by highest inner-CV AUPRC; cascade uses each fold's per-stage-selected variant.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from oud_utils import FROZEN_FOLDS_SHA256, align_outer_folds  # noqa: E402


DEFAULT_OUTER_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
    / "clinicalbert_task_adapted_multilabel" / "outer_cv"
)
LABEL_KEYS = ("y1", "y2", "y3")
STAGE_SPECS = {
    # D5: uniform AUPRC objective at every stage.
    "S1": {"embedding": "embedding_y1", "label": "y1", "metric": "AUPRC"},
    "S2": {"embedding": "embedding_y2", "label": "y2", "metric": "AUPRC"},
    "S3": {"embedding": "embedding_y2", "label": "y3", "metric": "AUPRC"},
}
STAGE_MODELS = {"S1": ("LR", "XGBoost", "RF"), "S2": ("LR", "XGBoost"), "S3": ("LR", "XGBoost")}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Nested downstream evaluation of fold-specific attention embeddings",
    )
    parser.add_argument("--outer-root", type=str, default="")
    parser.add_argument("--manifest", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument(
        "--variants", nargs="+", choices=["mean_mean", "full_attention"],
        default=["mean_mean", "full_attention"],
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--n-inner-folds", type=int, default=3)
    parser.add_argument("--n-trials", type=int, default=50)
    return parser.parse_args()


def safe_score(y_true, probability, metric_name: str):
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan
    if metric_name == "AUROC":
        return float(roc_auc_score(y_true, probability))
    if y_true.sum() == 0:
        return np.nan
    return float(average_precision_score(y_true, probability))


def best_f1_threshold(y_true, probability):
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    thresholds = np.arange(0.05, 0.95, 0.01)
    scores = [
        f1_score(y_true, probability >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(round(thresholds[int(np.argmax(scores))], 2))


def suggest_params(trial, stage: str, model_name: str):
    if model_name == "LR":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"]),
        }
    if model_name == "XGBoost":
        max_depth_hi = 4 if stage == "S3" else 6
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, max_depth_hi),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        }
    if model_name == "RF":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"]),
        }
    raise ValueError(f"Unknown model: {model_name}")


def make_model(model_name: str, params: dict, y_train, seed: int, xgb_device: str):
    if model_name == "LR":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=params["C"],
                penalty=params["penalty"],
                class_weight=None if params["class_weight"] == "none" else "balanced",
                solver="liblinear",
                max_iter=2000,
                random_state=seed,
            ),
        )
    if model_name == "XGBoost":
        positives = max(int(np.sum(y_train == 1)), 1)
        negatives = int(np.sum(y_train == 0))
        return xgb.XGBClassifier(
            **params,
            scale_pos_weight=max(1.0, negatives / positives),
            eval_metric="auc",
            tree_method="hist",
            device=xgb_device,
            random_state=seed,
            n_jobs=1 if xgb_device == "cuda" else -1,
            verbosity=0,
        )
    if model_name == "RF":
        model_params = dict(params)
        class_weight = model_params.pop("class_weight")
        return RandomForestClassifier(
            **model_params,
            class_weight=None if class_weight == "none" else "balanced",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def tune_and_predict(
    model_name: str,
    stage: str,
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    eligible: np.ndarray,
    outer_train_idx: np.ndarray,
    outer_heldout_idx: np.ndarray,
    n_inner_folds: int,
    n_trials: int,
    seed: int,
    xgb_device: str,
):
    """Nested Optuna search on outer_train, refit + predict outer heldout."""
    metric_name = STAGE_SPECS[stage]["metric"]
    eligible_train_local = eligible[outer_train_idx]
    fit_idx = outer_train_idx[eligible_train_local]
    if len(np.unique(target[fit_idx])) < 2:
        raise ValueError(f"{stage}/{model_name} outer_train has fewer than two classes")

    splitter = StratifiedGroupKFold(
        n_splits=n_inner_folds, shuffle=True, random_state=seed,
    )
    inner_splits = list(splitter.split(
        np.zeros(len(fit_idx)), target[fit_idx], groups[fit_idx],
    ))

    def objective(trial):
        params = suggest_params(trial, stage, model_name)
        scores = []
        inner_targets = []
        inner_probs = []
        for tr_local, va_local in inner_splits:
            tr = fit_idx[tr_local]
            va = fit_idx[va_local]
            if len(np.unique(target[tr])) < 2 or len(np.unique(target[va])) < 2:
                continue
            model = make_model(model_name, params, target[tr], seed, xgb_device)
            model.fit(features[tr], target[tr])
            prob = model.predict_proba(features[va])[:, 1]
            score = safe_score(target[va], prob, metric_name)
            if np.isfinite(score):
                scores.append(score)
            inner_targets.extend(target[va].tolist())
            inner_probs.extend(prob.tolist())
        if not scores:
            raise optuna.TrialPruned("No inner fold had both classes")
        trial.set_user_attr("inner_val_target", inner_targets)
        trial.set_user_attr("inner_val_prob", inner_probs)
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    inner_val_target = np.array(
        study.best_trial.user_attrs.get("inner_val_target", []), dtype=int,
    )
    inner_val_prob = np.array(
        study.best_trial.user_attrs.get("inner_val_prob", []), dtype=float,
    )
    threshold = best_f1_threshold(inner_val_target, inner_val_prob)

    final_model = make_model(
        model_name, study.best_params, target[fit_idx], seed, xgb_device,
    )
    final_model.fit(features[fit_idx], target[fit_idx])
    heldout_probability = final_model.predict_proba(features[outer_heldout_idx])[:, 1]
    return {
        "params": dict(study.best_params),
        "inner_cv_score": float(study.best_value),
        "threshold": threshold,
        "heldout_probability": heldout_probability,
    }


def load_fold_features(outer_root: Path, cohort_ids: np.ndarray, variant: str, outer_fold: int):
    embedding_file = (
        outer_root / f"fold_{outer_fold}" / variant
        / f"encounter_embeddings_{variant}.parquet"
    )
    if not embedding_file.exists():
        raise FileNotFoundError(f"Missing fold-specific embeddings: {embedding_file}")
    embeddings = pd.read_parquet(embedding_file).copy()
    embeddings["PATID"] = embeddings["PATID"].astype(str)
    embeddings["PATENCCSNID"] = embeddings["PATENCCSNID"].astype(str)
    if embeddings["PATENCCSNID"].duplicated().any():
        raise ValueError(f"Duplicate encounter IDs in {embedding_file}")
    indexed = embeddings.set_index("PATENCCSNID")
    missing = set(cohort_ids).difference(indexed.index)
    if missing:
        raise ValueError(f"{embedding_file} lacks {len(missing)} cohort encounters")
    stage_arrays = {}
    for stage in STAGE_SPECS:
        column = STAGE_SPECS[stage]["embedding"]
        stage_arrays[stage] = np.vstack(
            indexed.loc[cohort_ids, column].to_numpy()
        ).astype(np.float32)
        if stage_arrays[stage].shape[1] != 768 or not np.isfinite(stage_arrays[stage]).all():
            raise ValueError(f"Invalid embedding matrix in {embedding_file} for {stage}")
    return stage_arrays, embedding_file



def bootstrap_ci(y_true, probability, patients, metric_fn, n_bootstrap: int, seed: int):
    rng = np.random.default_rng(seed)
    unique_patients = np.unique(patients)
    patient_indices = {patient: np.where(patients == patient)[0] for patient in unique_patients}
    values = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_patients, len(unique_patients), replace=True)
        indices = np.concatenate([patient_indices[patient] for patient in sampled])
        if len(np.unique(y_true[indices])) < 2:
            continue
        values.append(metric_fn(y_true[indices], probability[indices]))
    values = np.asarray(values)
    if len(values) == 0:
        return np.nan, np.nan
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summarize_predictions(predictions, group_columns, n_bootstrap: int, seed: int):
    rows = []
    per_fold_rows = []
    for keys, group in predictions.groupby(group_columns, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        identity = dict(zip(group_columns, keys))
        valid = group[group["eligible"]].copy()
        y_true = valid["y_true"].to_numpy(dtype=int)
        probability = valid["probability"].to_numpy(dtype=float)
        prediction = valid["prediction"].to_numpy(dtype=int)
        auroc = roc_auc_score(y_true, probability)
        auprc = average_precision_score(y_true, probability)
        auroc_ci = bootstrap_ci(
            y_true, probability, valid["PATID"].to_numpy(), roc_auc_score,
            n_bootstrap, seed,
        )
        auprc_ci = bootstrap_ci(
            y_true, probability, valid["PATID"].to_numpy(), average_precision_score,
            n_bootstrap, seed,
        )
        rows.append({
            **identity,
            "Evaluation_scope": "outer_cv",
            "N": int(len(valid)),
            "Pos": int(y_true.sum()),
            "Pooled AUROC": auroc,
            "AUROC_lo": auroc_ci[0],
            "AUROC_hi": auroc_ci[1],
            "Pooled AUPRC": auprc,
            "AUPRC_lo": auprc_ci[0],
            "AUPRC_hi": auprc_ci[1],
            "Pooled F1": f1_score(y_true, prediction, zero_division=0),
            "Prec": precision_score(y_true, prediction, zero_division=0),
            "Rec": recall_score(y_true, prediction, zero_division=0),
        })
        for fold, fold_group in valid.groupby("outer_fold"):
            fold_y = fold_group["y_true"].to_numpy(dtype=int)
            fold_probability = fold_group["probability"].to_numpy(dtype=float)
            per_fold_rows.append({
                **identity,
                "outer_fold": int(fold),
                "N": int(len(fold_group)),
                "Pos": int(fold_y.sum()),
                "AUROC": safe_score(fold_y, fold_probability, "AUROC"),
                "AUPRC": safe_score(fold_y, fold_probability, "AUPRC"),
                "F1": f1_score(
                    fold_y, fold_group["prediction"].to_numpy(dtype=int), zero_division=0,
                ),
            })
    return pd.DataFrame(rows), pd.DataFrame(per_fold_rows)


def main():
    args = parse_args()
    outer_root = Path(args.outer_root).expanduser().resolve() if args.outer_root else DEFAULT_OUTER_ROOT
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else PROJECT_ROOT / "results"
        / "04_multilabel_prediction_clinicalbert" / "formal_outer_cv"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from oud_utils import load_frozen_folds
    folds_df = load_frozen_folds(project_root=PROJECT_ROOT).sort_values("PATENCCSNID").reset_index(drop=True)
    cohort_ids = folds_df["PATENCCSNID"].to_numpy()
    fold_ids = folds_df["outer_fold"].to_numpy(dtype=int)
    groups = folds_df["PATID"].to_numpy()
    targets = {
        "y1": folds_df["y1"].fillna(0).to_numpy(dtype=int),
        "y2": folds_df["y2"].fillna(0).to_numpy(dtype=int),
        "y3": folds_df["y3"].fillna(0).to_numpy(dtype=int),
    }
    eligibility = {
        "S1": np.ones(len(cohort_ids), dtype=bool),
        "S2": targets["y1"] == 1,
        "S3": targets["y2"] == 1,
    }

    # Cache: features[variant][outer_fold][stage] = ndarray
    features_cache: dict = {v: {} for v in args.variants}
    for variant in args.variants:
        for outer_fold in range(5):
            stages, path = load_fold_features(outer_root, cohort_ids, variant, outer_fold)
            features_cache[variant][outer_fold] = stages
            print(f"cache {variant}/fold_{outer_fold}: {path}")

    oof_rows = []
    hyperparameter_rows = []
    # inner_scores[variant, outer_fold, stage, model] = float
    # heldout_prob[variant, outer_fold, stage, model] = ndarray (len == n heldout)
    # threshold_map[variant, outer_fold, stage, model] = float
    inner_scores = {}
    heldout_prob = {}
    threshold_map = {}

    for variant in args.variants:
        for outer_fold in range(5):
            outer_train_idx = np.where(fold_ids != outer_fold)[0]
            outer_heldout_idx = np.where(fold_ids == outer_fold)[0]
            heldout_ids = cohort_ids[outer_heldout_idx]
            heldout_pat = groups[outer_heldout_idx]
            print(f"\n{variant} fold_{outer_fold}: train={len(outer_train_idx)} heldout={len(outer_heldout_idx)}")
            for stage, stage_spec in STAGE_SPECS.items():
                features = features_cache[variant][outer_fold][stage]
                target = targets[stage_spec["label"]]
                for model_name in STAGE_MODELS[stage]:
                    result = tune_and_predict(
                        model_name=model_name,
                        stage=stage,
                        features=features,
                        target=target,
                        groups=groups,
                        eligible=eligibility[stage],
                        outer_train_idx=outer_train_idx,
                        outer_heldout_idx=outer_heldout_idx,
                        n_inner_folds=args.n_inner_folds,
                        n_trials=args.n_trials,
                        seed=args.random_state + outer_fold,
                        xgb_device=args.xgb_device,
                    )
                    inner_scores[(variant, outer_fold, stage, model_name)] = result["inner_cv_score"]
                    heldout_prob[(variant, outer_fold, stage, model_name)] = result["heldout_probability"]
                    threshold_map[(variant, outer_fold, stage, model_name)] = result["threshold"]
                    hyperparameter_rows.append({
                        "variant": variant,
                        "outer_fold": outer_fold,
                        "stage": stage,
                        "model": model_name,
                        "selection_metric": stage_spec["metric"],
                        "inner_cv_score": result["inner_cv_score"],
                        "threshold": result["threshold"],
                        "params": json.dumps(result["params"], sort_keys=True),
                    })
                    for local_index, position in enumerate(outer_heldout_idx):
                        probability = float(result["heldout_probability"][local_index])
                        oof_rows.append({
                            "PATID": groups[position],
                            "PATENCCSNID": cohort_ids[position],
                            "outer_fold": outer_fold,
                            "strategy": variant,
                            "stage": stage,
                            "model": model_name,
                            "y_true": int(target[position]),
                            "eligible": bool(eligibility[stage][position]),
                            "probability": probability,
                            "threshold": result["threshold"],
                            "prediction": int(probability >= result["threshold"]),
                        })

    # D5 variant + model selection: per (outer_fold, stage), pick the (variant, model)
    # combination with the highest inner-CV AUPRC. Cascade uses the fold's per-stage
    # selection.
    selected_model_rows = []
    cascade_rows = []
    for outer_fold in range(5):
        outer_heldout_idx = np.where(fold_ids == outer_fold)[0]
        stage_selected = {}
        for stage in STAGE_SPECS:
            candidates = [
                (v, m, inner_scores[(v, outer_fold, stage, m)])
                for v in args.variants
                for m in STAGE_MODELS[stage]
            ]
            best_variant, best_model, best_score = max(
                candidates, key=lambda triple: (-np.inf if not np.isfinite(triple[2]) else triple[2])
            )
            stage_selected[stage] = (best_variant, best_model)
            selected_model_rows.append({
                "outer_fold": outer_fold,
                "stage": stage,
                "selected_variant": best_variant,
                "selected_model": best_model,
                "inner_cv_score": best_score,
                "threshold": threshold_map[(best_variant, outer_fold, stage, best_model)],
                "inner_scores_json": json.dumps({
                    f"{v}/{m}": inner_scores[(v, outer_fold, stage, m)]
                    for v in args.variants for m in STAGE_MODELS[stage]
                }, sort_keys=True),
            })

        selected_prob = {
            stage: heldout_prob[(stage_selected[stage][0], outer_fold, stage, stage_selected[stage][1])]
            for stage in STAGE_SPECS
        }
        heldout_ids = cohort_ids[outer_heldout_idx]
        heldout_pat = groups[outer_heldout_idx]
        heldout_targets = {
            "S1_related": targets["y1"][outer_heldout_idx],
            "cascade_overdose": (targets["y1"] * targets["y2"])[outer_heldout_idx],
            "cascade_intentional": (targets["y1"] * targets["y2"] * targets["y3"])[outer_heldout_idx],
        }
        heldout_probs = {
            "S1_related": selected_prob["S1"],
            "cascade_overdose": selected_prob["S1"] * selected_prob["S2"],
            "cascade_intentional": (
                selected_prob["S1"] * selected_prob["S2"] * selected_prob["S3"]
            ),
        }
        # Cascade threshold is intentionally omitted here (see D5 memo in
        # src/multimodal_experiment.py). Consumers may derive it from the
        # per-fold stage thresholds in fold_selected_models.csv if needed.
        for task in heldout_probs:
            for local_index in range(len(outer_heldout_idx)):
                cascade_rows.append({
                    "PATID": heldout_pat[local_index],
                    "PATENCCSNID": heldout_ids[local_index],
                    "outer_fold": outer_fold,
                    "task": task,
                    "y_true": int(heldout_targets[task][local_index]),
                    "eligible": True,
                    "probability": float(heldout_probs[task][local_index]),
                    "S1_variant_model": f"{stage_selected['S1'][0]}/{stage_selected['S1'][1]}",
                    "S2_variant_model": f"{stage_selected['S2'][0]}/{stage_selected['S2'][1]}",
                    "S3_variant_model": f"{stage_selected['S3'][0]}/{stage_selected['S3'][1]}",
                })

    oof = pd.DataFrame(oof_rows)
    cascade_oof = pd.DataFrame(cascade_rows)
    expected_oof_rows = 721 * sum(len(models) for models in STAGE_MODELS.values()) * len(args.variants)
    if len(oof) != expected_oof_rows:
        raise ValueError(f"Expected {expected_oof_rows} OOF rows, found {len(oof)}")
    if oof.duplicated(["PATENCCSNID", "strategy", "stage", "model"]).any():
        raise ValueError("OOF predictions contain duplicate keys")
    if not np.isfinite(oof["probability"]).all():
        raise ValueError("OOF predictions contain non-finite probabilities")

    conditional_metrics, per_fold_metrics = summarize_predictions(
        oof, ["strategy", "stage", "model"], args.bootstrap_n, args.random_state,
    )
    # Cascade oof has no `prediction`/`threshold` columns anymore; build them
    # from `probability` >= 0.5 for the summarize helper's F1 (kept as-is for
    # backward-compat; the F1 column is informational only).
    cascade_for_summary = cascade_oof.copy()
    cascade_for_summary["prediction"] = (
        cascade_for_summary["probability"] >= 0.5
    ).astype(int)
    cascade_for_summary["threshold"] = 0.5
    cascade_metrics, cascade_per_fold = summarize_predictions(
        cascade_for_summary, ["task"], args.bootstrap_n, args.random_state,
    )
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    cascade_oof.to_csv(output_dir / "cascade_oof_predictions.csv", index=False)
    conditional_metrics.to_csv(output_dir / "table2_conditional_metrics.csv", index=False)
    per_fold_metrics.to_csv(output_dir / "table2b_per_fold_metrics.csv", index=False)
    cascade_metrics.to_csv(output_dir / "table3_cascade_metrics.csv", index=False)
    cascade_per_fold.to_csv(output_dir / "table3b_cascade_per_fold_metrics.csv", index=False)
    pd.DataFrame(hyperparameter_rows).to_csv(output_dir / "best_hyperparams.csv", index=False)
    pd.DataFrame(selected_model_rows).to_csv(output_dir / "fold_selected_models.csv", index=False)

    summary = {
        "evaluation_scope": "outer_cv",
        "folds_source": "data/folds.csv",
        "folds_sha256": FROZEN_FOLDS_SHA256,
        "outer_root": str(outer_root),
        "variants": args.variants,
        "n_encounters": int(len(cohort_ids)),
        "n_patients": int(pd.Series(groups).nunique()),
        "n_oof_rows": int(len(oof)),
        "n_cascade_oof_rows": int(len(cascade_oof)),
        "output_dir": str(output_dir),
        "args": vars(args),
        "d5_protocol": {
            "n_inner_folds": args.n_inner_folds,
            "inner_seed_rule": "random_state + outer_fold",
            "n_trials": args.n_trials,
            "stage_objective": {stage: STAGE_SPECS[stage]["metric"] for stage in STAGE_SPECS},
            "threshold_source": "per_fold_inner_cv",
            "selection_rule": "variant+model chosen per (outer_fold, stage) by inner-CV AUPRC",
        },
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()