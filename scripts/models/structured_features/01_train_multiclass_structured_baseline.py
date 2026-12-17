"""Train flat four-class structured-feature baselines with nested grouped CV."""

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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multiclass_multimodal_experiment import (
    PROBABILITY_COLUMNS,
    group_bootstrap,
    metric_values,
)
from oud_utils import (
    FROZEN_FOLDS_SHA256,
    MULTICLASS_ORDER,
    MULTICLASS_SHORT,
    align_outer_folds,
    load_multiclass_cohort,
)


MODEL_ORDER = ("LR", "XGBoost", "RF")
DISPLAY_LABELS = {
    "LR": "Logistic regression",
    "XGBoost": "XGBoost",
    "RF": "Random forest",
}
# Shared log-loss objective: rank-only AUROC let XGBoost pick unstable models (scripts/archive/diagnostics/diag_xgboost_auroc_tuning.py).
OBJECTIVE_NAMES = {"logloss": "Neg multiclass log loss", "auroc": "Macro OVR AUROC"}
TUNE_OBJECTIVES = {model: OBJECTIVE_NAMES["logloss"] for model in MODEL_ORDER}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train flat four-class structured-feature baselines",
    )
    parser.add_argument("--models", default=",".join(MODEL_ORDER))
    # D5: single 50-trial budget for every model.
    parser.add_argument("--n-trials-lr", type=int, default=50)
    parser.add_argument("--n-trials-xgboost", type=int, default=50)
    parser.add_argument("--n-trials-rf", type=int, default=50)
    parser.add_argument("--n-outer-folds", type=int, default=5)
    parser.add_argument("--n-inner-folds", type=int, default=3)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cpu")
    # auroc = sensitivity analysis only; the main analysis tunes every model on log loss.
    parser.add_argument("--objective", choices=["logloss", "auroc"], default="logloss")
    # Cap per-process CPU threads; -1 oversubscribes when several jobs share the host.
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--results-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def suggest_params(trial, model_name):
    if model_name == "LR":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["none", "balanced"],
            ),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 0.1, 10.0, log=True,
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.3, 1.0),
            "gamma": trial.suggest_float("gamma", 1e-6, 5.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            "balanced_weights": trial.suggest_categorical(
                "balanced_weights", [False, True],
            ),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
        "max_depth": trial.suggest_int("max_depth", 2, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", 0.5, 1.0],
        ),
        "class_weight": trial.suggest_categorical(
            "class_weight", ["none", "balanced"],
        ),
    }


def build_model(model_name, params, seed, xgb_device, n_jobs=-1):
    if model_name == "LR":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                C=params["C"],
                class_weight=None if params["class_weight"] == "none" else "balanced",
                solver="lbfgs",
                max_iter=3000,
                random_state=seed,
            ),
        )
    if model_name == "XGBoost":
        model_params = {
            key: value for key, value in params.items() if key != "balanced_weights"
        }
        return make_pipeline(
            SimpleImputer(strategy="median"),
            xgb.XGBClassifier(
                **model_params,
                objective="multi:softprob",
                num_class=len(MULTICLASS_ORDER),
                eval_metric="mlogloss",
                tree_method="hist",
                device=xgb_device,
                random_state=seed,
                # Single thread is fastest at n~600 and keeps results thread-count independent.
                n_jobs=1,
                verbosity=0,
            ),
        )
    rf_params = {key: value for key, value in params.items() if key != "class_weight"}
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            **rf_params,
            class_weight=None if params["class_weight"] == "none" else "balanced",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    )


def fit_model(model_name, params, features, target, seed, xgb_device, n_jobs=-1):
    model = build_model(model_name, params, seed, xgb_device, n_jobs)
    fit_kwargs = {}
    if model_name == "XGBoost" and params.get("balanced_weights", False):
        fit_kwargs["xgbclassifier__sample_weight"] = compute_sample_weight(
            "balanced", target,
        )
    return model.fit(features, target, **fit_kwargs)


def multiclass_log_loss(target, probability):
    probability = np.clip(probability, 1e-15, 1.0)
    return float(log_loss(
        target,
        probability / probability.sum(axis=1, keepdims=True),
        labels=np.arange(len(MULTICLASS_ORDER)),
    ))


def feature_importance(model_name, model, feature_names):
    estimator = model[-1]
    if model_name == "LR":
        values = np.abs(estimator.coef_).mean(axis=0)
        kind = "mean absolute standardized coefficient"
    else:
        values = estimator.feature_importances_
        kind = "impurity importance"
    return pd.DataFrame({
        "feature": feature_names,
        "importance": values,
        "importance_type": kind,
    })


def tune_outer(
    model_name, features, target, groups, train_indices, args, outer_fold,
):
    splitter = StratifiedGroupKFold(
        n_splits=args.n_inner_folds,
        shuffle=True,
        random_state=args.random_state + outer_fold,
    )
    splits = list(splitter.split(
        np.zeros(len(train_indices)), target[train_indices], groups[train_indices],
    ))

    def objective(trial):
        params = suggest_params(trial, model_name)
        scores = []
        for inner_fold, (train_local, validation_local) in enumerate(splits):
            train = train_indices[train_local]
            validation = train_indices[validation_local]
            model = fit_model(
                model_name, params, features[train], target[train],
                args.random_state + outer_fold * 100 + inner_fold,
                args.xgb_device, args.n_jobs,
            )
            probability = model.predict_proba(features[validation])
            if TUNE_OBJECTIVES[model_name] == "Neg multiclass log loss":
                scores.append(-multiclass_log_loss(target[validation], probability))
                continue
            score = metric_values(target[validation], probability)["Macro OVR AUROC"]
            if np.isfinite(score):
                scores.append(score)
        if not scores:
            raise optuna.TrialPruned("No inner fold contained all four classes")
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.random_state + outer_fold),
    )
    study.optimize(objective, n_trials=args.trial_counts[model_name], show_progress_bar=False)
    return study


def main():
    args = parse_args()
    TUNE_OBJECTIVES.update({model: OBJECTIVE_NAMES[args.objective] for model in MODEL_ORDER})
    args.trial_counts = {
        "LR": args.n_trials_lr,
        "XGBoost": args.n_trials_xgboost,
        "RF": args.n_trials_rf,
    }
    selected_models = tuple(
        model.strip() for model in args.models.split(",") if model.strip()
    )
    unknown = set(selected_models).difference(MODEL_ORDER)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    if any(args.trial_counts[model] < 1 for model in selected_models):
        raise ValueError("All selected model trial counts must be positive")
    if args.n_inner_folds < 2 or args.bootstrap_n < 1:
        raise ValueError("n-inner-folds must be at least 2 and bootstrap-n positive")

    feature_dir = PROJECT_ROOT / "data" / "processed" / "feature" / "structured"
    labels_path = (
        PROJECT_ROOT / "data" / "processed" / "ground truth"
        / "ground_truth_labels.parquet"
    )
    cohort, feature_names = load_multiclass_cohort(feature_dir, labels_path)
    cohort["PATID"] = cohort["PATID"].astype(str)
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    features = cohort[feature_names].to_numpy(dtype=np.float32)
    target = cohort["class_id"].to_numpy()
    groups = cohort["PATID"].to_numpy()
    fold_ids = align_outer_folds(cohort["PATENCCSNID"], project_root=PROJECT_ROOT)
    if set(fold_ids) != set(range(args.n_outer_folds)):
        raise ValueError(f"data/folds.csv does not populate every outer fold {sorted(set(fold_ids))}")
    folds = [
        (np.where(fold_ids != fold)[0], np.where(fold_ids == fold)[0])
        for fold in range(args.n_outer_folds)
    ]
    if pd.DataFrame({"PATID": groups, "fold": fold_ids}).groupby(
        "PATID"
    )["fold"].nunique().max() != 1:
        raise ValueError("A patient crosses outer folds in data/folds.csv")

    print(f"Cohort={len(cohort)} encounters/{cohort.PATID.nunique()} patients")
    print(cohort["multiclass_label"].value_counts().reindex(MULTICLASS_ORDER).to_string())
    if args.dry_run:
        print("Dry run complete: flat labels, features, and grouped folds validated.")
        return

    results_dir = (
        Path(args.results_dir).expanduser().resolve()
        if args.results_dir
        else PROJECT_ROOT / "results" / "01_structured_features_multiclass_baseline"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    oof_rows = []
    parameter_rows = []
    importance_rows = []

    for model_name in selected_models:
        print(f"\n{DISPLAY_LABELS[model_name]} | tune={TUNE_OBJECTIVES[model_name]}")
        for outer_fold, (train, validation) in enumerate(folds):
            study = tune_outer(
                model_name, features, target, groups, train, args, outer_fold,
            )
            model = fit_model(
                model_name, study.best_params, features[train], target[train],
                args.random_state + outer_fold, args.xgb_device, args.n_jobs,
            )
            probability = model.predict_proba(features[validation])
            prediction = probability.argmax(axis=1)
            parameter_rows.append({
                "model": model_name,
                "outer_fold": outer_fold,
                "objective": TUNE_OBJECTIVES[model_name],
                "inner_cv_score": study.best_value,
                "params_json": json.dumps(study.best_params, sort_keys=True),
            })
            importance = feature_importance(model_name, model, feature_names)
            importance["model"] = model_name
            importance["outer_fold"] = outer_fold
            importance_rows.append(importance)
            for local_position, position in enumerate(validation):
                row = {
                    "PATID": cohort.iloc[position]["PATID"],
                    "PATENCCSNID": cohort.iloc[position]["PATENCCSNID"],
                    "outer_fold": outer_fold,
                    "model": model_name,
                    "true_class_id": int(target[position]),
                    "true_class": MULTICLASS_ORDER[target[position]],
                    "predicted_class_id": int(prediction[local_position]),
                    "predicted_class": MULTICLASS_ORDER[prediction[local_position]],
                }
                row.update({
                    column: float(probability[local_position, class_id])
                    for class_id, column in enumerate(PROBABILITY_COLUMNS)
                })
                oof_rows.append(row)

    oof = pd.DataFrame(oof_rows)
    expected = len(cohort) * len(selected_models)
    if len(oof) != expected or oof[PROBABILITY_COLUMNS].isna().any().any():
        raise RuntimeError(f"Incomplete OOF predictions: expected {expected}, got {len(oof)}")

    pooled_rows = []
    fold_rows = []
    confusion_rows = []
    for model_name, frame in oof.groupby("model", sort=False):
        model_target = frame["true_class_id"].to_numpy(dtype=int)
        probability = frame[PROBABILITY_COLUMNS].to_numpy(dtype=float)
        metrics = metric_values(model_target, probability)
        bootstrap = group_bootstrap(
            model_target,
            probability,
            frame["PATID"].to_numpy(),
            args.bootstrap_n,
            args.random_state,
        )
        pooled_rows.append({
            "model": model_name,
            "label": DISPLAY_LABELS[model_name],
            "n": len(frame),
            **metrics,
            "AUROC_lo": bootstrap["Macro OVR AUROC"].quantile(0.025),
            "AUROC_hi": bootstrap["Macro OVR AUROC"].quantile(0.975),
            "AUPRC_lo": bootstrap["Macro OVR AUPRC"].quantile(0.025),
            "AUPRC_hi": bootstrap["Macro OVR AUPRC"].quantile(0.975),
        })
        for outer_fold, fold_frame in frame.groupby("outer_fold"):
            fold_rows.append({
                "model": model_name,
                "outer_fold": int(outer_fold),
                "n": len(fold_frame),
                **metric_values(
                    fold_frame["true_class_id"].to_numpy(dtype=int),
                    fold_frame[PROBABILITY_COLUMNS].to_numpy(dtype=float),
                ),
            })
        matrix = confusion_matrix(
            model_target,
            probability.argmax(axis=1),
            labels=np.arange(len(MULTICLASS_ORDER)),
        )
        for true_id, true_label in enumerate(MULTICLASS_ORDER):
            for predicted_id, predicted_label in enumerate(MULTICLASS_ORDER):
                confusion_rows.append({
                    "model": model_name,
                    "true_class_id": true_id,
                    "true_class": true_label,
                    "predicted_class_id": predicted_id,
                    "predicted_class": predicted_label,
                    "count": int(matrix[true_id, predicted_id]),
                    "row_proportion": float(
                        matrix[true_id, predicted_id] / matrix[true_id].sum()
                    ),
                })

    pd.DataFrame({
        "fold": range(args.n_outer_folds),
        "validation_encounters": [
            int((fold_ids == fold).sum()) for fold in range(args.n_outer_folds)
        ],
        "validation_patients": [
            int(cohort.loc[fold_ids == fold, "PATID"].nunique())
            for fold in range(args.n_outer_folds)
        ],
    }).to_csv(results_dir / "table1_cohort_folds.csv", index=False)
    pd.DataFrame(pooled_rows).to_csv(results_dir / "table2_pooled_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(results_dir / "table2b_per_fold_metrics.csv", index=False)
    oof.to_csv(results_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(results_dir / "best_hyperparams.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(
        results_dir / "confusion_matrix.csv", index=False,
    )
    importance = pd.concat(importance_rows, ignore_index=True)
    importance_summary = (
        importance.groupby(["model", "feature", "importance_type"], as_index=False)
        ["importance"].agg(["mean", "std"]).reset_index()
        .sort_values(["model", "mean"], ascending=[True, False])
    )
    importance_summary.to_csv(results_dir / "feature_importance.csv", index=False)
    run_summary = {
        "task": "flat_multiclass",
        "class_order": list(MULTICLASS_ORDER),
        "class_labels": list(MULTICLASS_SHORT),
        "folds_source": "data/folds.csv",
        "folds_sha256": FROZEN_FOLDS_SHA256,
        "models": list(selected_models),
        "n_encounters": len(cohort),
        "n_patients": int(cohort.PATID.nunique()),
        "n_outer_folds": args.n_outer_folds,
        "n_inner_folds": args.n_inner_folds,
        "trial_counts": args.trial_counts,
        "xgb_device": args.xgb_device,
        "n_jobs": args.n_jobs,
        "d5_protocol": {
            "n_inner_folds": args.n_inner_folds,
            "inner_seed_rule": "random_state + outer_fold",
            "n_trials": args.trial_counts,
            "stage_objective": {
                model: TUNE_OBJECTIVES[model] for model in selected_models
            },
            "threshold_source": "none",
        },
    }
    (results_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print(pd.DataFrame(pooled_rows)[[
        "label", "n", "Macro OVR AUROC", "Macro OVR AUPRC", "Accuracy", "Macro F1",
    ]].to_string(index=False))
    print(f"\nSaved artifacts to {results_dir}")


if __name__ == "__main__":
    main()
