"""Evaluate flat four-class classifiers on fold-specific ClinicalBERT embeddings.

D5 protocol: nested 5×3 patient-grouped CV with Optuna TPE (50 trials per
(strategy, model)), inner seed 42+outer_fold, macro OVR AUROC selection.
Produces per-strategy tables plus an inner-CV-selected best strategy per model.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.utils.class_weight import compute_sample_weight


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from oud_utils import (
    FROZEN_FOLDS_SHA256,
    MULTICLASS_ORDER,
    MULTICLASS_SHORT,
    align_outer_folds,
    load_multiclass_cohort,
)


MODEL_ORDER = ("LR", "XGBoost")
PROBABILITY_COLUMNS = [f"prob_{label}" for label in MULTICLASS_ORDER]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tune flat four-class classifiers and write ClinicalBERT results",
    )
    # D5: 50 trials per cell.
    parser.add_argument("--n-trials-lr", type=int, default=50)
    parser.add_argument("--n-trials-xgboost", type=int, default=50)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-inner-folds", type=int, default=3)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--results-dir", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def macro_ovr_auroc(target, probability):
    if set(np.unique(target)) != set(range(len(MULTICLASS_ORDER))):
        return np.nan
    return float(roc_auc_score(
        target,
        probability,
        labels=np.arange(len(MULTICLASS_ORDER)),
        multi_class="ovr",
        average="macro",
    ))


def macro_ovr_auprc(target, probability):
    one_hot = label_binarize(target, classes=np.arange(len(MULTICLASS_ORDER)))
    if (one_hot.sum(axis=0) == 0).any():
        return np.nan
    return float(average_precision_score(one_hot, probability, average="macro"))


def build_model(model_name: str, params: dict, seed: int, device: str):
    if model_name == "LR":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=params["C"],
                class_weight=None if params["class_weight"] == "none" else "balanced",
                solver="lbfgs",
                max_iter=3000,
                random_state=seed,
            ),
        )
    xgb_params = {key: value for key, value in params.items() if key != "balanced_weights"}
    return xgb.XGBClassifier(
        **xgb_params,
        objective="multi:softprob",
        num_class=len(MULTICLASS_ORDER),
        eval_metric="mlogloss",
        tree_method="hist",
        device=device,
        random_state=seed,
        n_jobs=1 if device == "cuda" else -1,
        verbosity=0,
    )


def fit_model(model_name, params, features, target, seed, device):
    model = build_model(model_name, params, seed, device)
    fit_kwargs = {}
    if model_name == "XGBoost" and params.get("balanced_weights", False):
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", target)
    return model.fit(features, target, **fit_kwargs)


def suggest_params(trial, model_name: str):
    if model_name == "LR":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["none", "balanced"],
            ),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "balanced_weights": trial.suggest_categorical(
            "balanced_weights", [False, True],
        ),
    }


def tune_model(model_name, features, target, folds, trials, seed, device):
    def objective(trial):
        params = suggest_params(trial, model_name)
        scores = []
        for fold, (train, validation) in enumerate(folds):
            model = fit_model(
                model_name, params, features[train], target[train],
                seed + fold, device,
            )
            score = macro_ovr_auroc(target[validation], model.predict_proba(features[validation]))
            if np.isfinite(score):
                scores.append(score)
        if not scores:
            raise optuna.TrialPruned("No validation fold contained all four classes")
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=trials, show_progress_bar=True)
    return study


def metric_values(target, probability):
    prediction = probability.argmax(axis=1)
    return {
        "Macro OVR AUROC": macro_ovr_auroc(target, probability),
        "Macro OVR AUPRC": macro_ovr_auprc(target, probability),
        "Accuracy": accuracy_score(target, prediction),
        "Balanced accuracy": balanced_accuracy_score(target, prediction),
        "Macro F1": f1_score(target, prediction, average="macro", zero_division=0),
        "Weighted F1": f1_score(target, prediction, average="weighted", zero_division=0),
        "Macro precision": precision_score(
            target, prediction, average="macro", zero_division=0,
        ),
        "Macro recall": recall_score(
            target, prediction, average="macro", zero_division=0,
        ),
    }


def group_bootstrap(target, probability, groups, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    positions = {group: np.where(groups == group)[0] for group in unique_groups}
    values = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, len(unique_groups), replace=True)
        indices = np.concatenate([positions[group] for group in sampled_groups])
        metrics = metric_values(target[indices], probability[indices])
        if np.isfinite(metrics["Macro OVR AUROC"]):
            values.append(metrics)
    if not values:
        raise RuntimeError("No valid patient bootstrap samples")
    return pd.DataFrame(values)


def validate_xgb_device(device: str, seed: int):
    features = np.eye(4, dtype=np.float32)
    target = np.arange(4)
    model = xgb.XGBClassifier(
        n_estimators=2,
        max_depth=1,
        objective="multi:softprob",
        num_class=4,
        tree_method="hist",
        device=device,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    ).fit(features, target)
    if model.predict_proba(features).shape != (4, 4):
        raise RuntimeError("XGBoost did not return four-class probabilities")


def outer_cv_strategy_specs(embedding_root: Path, n_folds: int):
    outer_root = embedding_root / "clinicalbert_task_adapted_multiclass" / "outer_cv"
    pretrained_file = (
        embedding_root / "clinicalbert_pretrained" / "encounter_level"
        / "encounter_embeddings_mean_mean.parquet"
    )
    specs = [
        {
            "family": "pretrained",
            "key": "pretrained_mean_mean",
            "label": "Pretrained mean-to-mean baseline",
            "embedding_col": "encounter_embedding",
            "scope": "shared",
            "file": pretrained_file,
            "fold_files": {},
        },
    ]
    for variant in ("mean_mean", "full_attention"):
        specs.append({
            "family": "task_adapted_multiclass",
            "key": variant,
            "label": (
                "Task-adapted mean-to-mean baseline"
                if variant == "mean_mean" else "Task-adapted full attention"
            ),
            "embedding_col": "embedding_multiclass",
            "scope": "fold_specific",
            "file": None,
            "fold_files": {
                fold: outer_root / f"fold_{fold}" / variant
                / f"encounter_embeddings_{variant}.parquet"
                for fold in range(n_folds)
            },
        })
    return specs


def load_features(embedding_path: Path, embedding_col: str, cohort_ids):
    embeddings = pd.read_parquet(embedding_path).copy()
    required = {"PATENCCSNID", embedding_col}
    missing = required.difference(embeddings.columns)
    if missing:
        raise ValueError(f"{embedding_path} is missing columns: {sorted(missing)}")
    embeddings["PATENCCSNID"] = embeddings["PATENCCSNID"].astype(str)
    if embeddings["PATENCCSNID"].duplicated().any():
        raise ValueError(f"Duplicate encounter IDs in {embedding_path}")
    indexed = embeddings.set_index("PATENCCSNID")
    missing_ids = set(cohort_ids).difference(indexed.index)
    if missing_ids:
        raise ValueError(
            f"{embedding_path} lacks {len(missing_ids)} cohort encounters"
        )
    features = np.vstack(
        indexed.loc[cohort_ids, embedding_col].to_numpy()
    ).astype(np.float32)
    if features.shape != (len(cohort_ids), 768) or not np.isfinite(features).all():
        raise ValueError(f"Invalid embedding matrix at {embedding_path}: {features.shape}")
    return features


def outer_cv_run(args, results_dir, embedding_root, feature_dir, labels_path):
    trial_counts = {"LR": args.n_trials_lr, "XGBoost": args.n_trials_xgboost}
    if args.n_inner_folds < 2:
        raise ValueError("--n-inner-folds must be at least 2 for outer_cv scope")
    validate_xgb_device(args.xgb_device, args.random_state)

    cohort, _ = load_multiclass_cohort(feature_dir, labels_path)
    cohort["PATID"] = cohort["PATID"].astype(str)
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    target_full = cohort["class_id"].to_numpy()
    groups_full = cohort["PATID"].to_numpy()
    cohort_ids = cohort["PATENCCSNID"].to_numpy()

    fold_ids_full = align_outer_folds(cohort_ids, project_root=PROJECT_ROOT)
    if set(fold_ids_full) != set(range(args.n_folds)):
        raise ValueError(
            f"data/folds.csv does not populate every outer fold: {sorted(set(fold_ids_full))}"
        )

    specs = outer_cv_strategy_specs(embedding_root, args.n_folds)
    missing_files = []
    for spec in specs:
        if spec["scope"] == "shared" and not spec["file"].exists():
            missing_files.append(str(spec["file"]))
        elif spec["scope"] == "fold_specific":
            for path in spec["fold_files"].values():
                if not path.exists():
                    missing_files.append(str(path))
    if missing_files:
        raise FileNotFoundError(
            "Missing embedding artifacts (run run_multiclass_outer_cv.py first): "
            + ", ".join(missing_files)
        )

    features_cache = {}
    for spec in specs:
        if spec["scope"] == "shared":
            shared = load_features(spec["file"], spec["embedding_col"], cohort_ids)
            features_cache[spec["key"]] = {fold: shared for fold in range(args.n_folds)}
        else:
            features_cache[spec["key"]] = {
                fold: load_features(spec["fold_files"][fold], spec["embedding_col"], cohort_ids)
                for fold in range(args.n_folds)
            }
        print(
            f"{spec['key']}: fold-shape {features_cache[spec['key']][0].shape} scope={spec['scope']}"
        )

    if args.dry_run:
        print("Dry run complete: manifest, folds, and per-fold embeddings validated.")
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pooled_rows = []
    fold_rows = []
    parameter_rows = []
    oof_rows = []
    confusion_rows = []

    inner_scores = {}
    heldout_prob = {}
    for spec in specs:
        for model_name in MODEL_ORDER:
            probability_matrix = np.full(
                (len(cohort), len(MULTICLASS_ORDER)), np.nan, dtype=float,
            )
            per_fold_tune = []
            for outer_fold in range(args.n_folds):
                train_idx = np.where(fold_ids_full != outer_fold)[0]
                heldout_idx = np.where(fold_ids_full == outer_fold)[0]
                features = features_cache[spec["key"]][outer_fold]

                splitter = StratifiedGroupKFold(
                    n_splits=args.n_inner_folds, shuffle=True,
                    random_state=args.random_state + outer_fold,
                )
                inner_splits = list(splitter.split(
                    np.zeros(len(train_idx)),
                    target_full[train_idx],
                    groups_full[train_idx],
                ))
                inner_folds = [
                    (train_idx[tr], train_idx[vl]) for tr, vl in inner_splits
                ]
                study = tune_model(
                    model_name, features, target_full, inner_folds,
                    trial_counts[model_name],
                    args.random_state + outer_fold, args.xgb_device,
                )
                per_fold_tune.append(study.best_value)
                inner_scores[(spec["key"], model_name, outer_fold)] = float(study.best_value)
                parameter_rows.append({
                    "family": spec["family"],
                    "strategy": spec["key"],
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "objective": "Macro OVR AUROC (inner CV)",
                    "best_score": study.best_value,
                    "params_json": json.dumps(study.best_params, sort_keys=True),
                })
                model = fit_model(
                    model_name, study.best_params, features[train_idx],
                    target_full[train_idx],
                    args.random_state + outer_fold, args.xgb_device,
                )
                probability_matrix[heldout_idx] = model.predict_proba(features[heldout_idx])
                heldout_prob[(spec["key"], model_name, outer_fold)] = probability_matrix[heldout_idx].copy()

            if not np.isfinite(probability_matrix).all():
                raise RuntimeError(
                    f"Incomplete OOF probability matrix for {spec['key']}/{model_name}"
                )
            metrics = metric_values(target_full, probability_matrix)
            bootstrap = group_bootstrap(
                target_full, probability_matrix, groups_full,
                args.bootstrap_n, args.random_state,
            )
            pooled_rows.append({
                "Family": spec["family"],
                "Strategy": spec["key"],
                "Label": spec["label"],
                "Model": model_name,
                "N": len(target_full),
                "Mean inner-CV Macro OVR AUROC": float(np.mean(per_fold_tune)),
                **metrics,
                "AUROC 95%CI": (
                    f"[{bootstrap['Macro OVR AUROC'].quantile(0.025):.3f}, "
                    f"{bootstrap['Macro OVR AUROC'].quantile(0.975):.3f}]"
                ),
                "AUPRC 95%CI": (
                    f"[{bootstrap['Macro OVR AUPRC'].quantile(0.025):.3f}, "
                    f"{bootstrap['Macro OVR AUPRC'].quantile(0.975):.3f}]"
                ),
            })
            for fold in range(args.n_folds):
                selected = fold_ids_full == fold
                fold_rows.append({
                    "Family": spec["family"],
                    "Strategy": spec["key"],
                    "Model": model_name,
                    "fold": fold,
                    "N": int(selected.sum()),
                    **metric_values(target_full[selected], probability_matrix[selected]),
                })
            matrix = confusion_matrix(
                target_full, probability_matrix.argmax(axis=1),
                labels=np.arange(len(MULTICLASS_ORDER)),
            )
            for true_id, true_label in enumerate(MULTICLASS_ORDER):
                for predicted_id, predicted_label in enumerate(MULTICLASS_ORDER):
                    confusion_rows.append({
                        "Family": spec["family"],
                        "Strategy": spec["key"],
                        "Model": model_name,
                        "true_class_id": true_id,
                        "true_class": true_label,
                        "predicted_class_id": predicted_id,
                        "predicted_class": predicted_label,
                        "count": int(matrix[true_id, predicted_id]),
                        "row_proportion": float(
                            matrix[true_id, predicted_id] / matrix[true_id].sum()
                        ),
                    })
            prediction = probability_matrix.argmax(axis=1)
            for position in range(len(cohort)):
                row = {
                    "PATENCCSNID": cohort_ids[position],
                    "PATID": cohort.iloc[position]["PATID"],
                    "fold": int(fold_ids_full[position]),
                    "family": spec["family"],
                    "strategy": spec["key"],
                    "model": model_name,
                    "true_class_id": int(target_full[position]),
                    "true_class": MULTICLASS_ORDER[target_full[position]],
                    "predicted_class_id": int(prediction[position]),
                    "predicted_class": MULTICLASS_ORDER[prediction[position]],
                }
                row.update({
                    column: float(probability_matrix[position, class_id])
                    for class_id, column in enumerate(PROBABILITY_COLUMNS)
                })
                oof_rows.append(row)

    strategy_keys = [spec["key"] for spec in specs]
    strategy_labels = {spec["key"]: spec["label"] for spec in specs}
    strategy_families = {spec["key"]: spec["family"] for spec in specs}
    fold_selected_rows = []
    for model_name in MODEL_ORDER:
        auto_prob = np.full((len(cohort), len(MULTICLASS_ORDER)), np.nan, dtype=float)
        for outer_fold in range(args.n_folds):
            scores = {k: inner_scores[(k, model_name, outer_fold)] for k in strategy_keys}
            best_key = max(scores, key=scores.get)
            heldout_idx = np.where(fold_ids_full == outer_fold)[0]
            auto_prob[heldout_idx] = heldout_prob[(best_key, model_name, outer_fold)]
            fold_selected_rows.append({
                "model": model_name,
                "outer_fold": outer_fold,
                "selected_strategy": best_key,
                "inner_cv_score": scores[best_key],
                "inner_scores_json": json.dumps(scores, sort_keys=True),
            })
        if not np.isfinite(auto_prob).all():
            raise RuntimeError(f"Incomplete auto-selected OOF for model {model_name}")
        auto_metrics = metric_values(target_full, auto_prob)
        auto_bootstrap = group_bootstrap(
            target_full, auto_prob, groups_full, args.bootstrap_n, args.random_state,
        )
        pooled_rows.append({
            "Family": "auto",
            "Strategy": "inner_cv_selected",
            "Label": "Inner-CV selected strategy per fold",
            "Model": model_name,
            "N": len(target_full),
            "Mean inner-CV Macro OVR AUROC": float(np.mean([
                inner_scores[(fold_selected_rows[-args.n_folds + f]["selected_strategy"], model_name, f)]
                for f in range(args.n_folds)
            ])),
            **auto_metrics,
            "AUROC 95%CI": (
                f"[{auto_bootstrap['Macro OVR AUROC'].quantile(0.025):.3f}, "
                f"{auto_bootstrap['Macro OVR AUROC'].quantile(0.975):.3f}]"
            ),
            "AUPRC 95%CI": (
                f"[{auto_bootstrap['Macro OVR AUPRC'].quantile(0.025):.3f}, "
                f"{auto_bootstrap['Macro OVR AUPRC'].quantile(0.975):.3f}]"
            ),
        })
        for fold in range(args.n_folds):
            selected = fold_ids_full == fold
            fold_rows.append({
                "Family": "auto",
                "Strategy": "inner_cv_selected",
                "Model": model_name,
                "fold": fold,
                "N": int(selected.sum()),
                **metric_values(target_full[selected], auto_prob[selected]),
            })

    pd.DataFrame({
        "fold": range(args.n_folds),
        "validation_encounters": [
            int((fold_ids_full == fold).sum()) for fold in range(args.n_folds)
        ],
        "validation_patients": [
            int(cohort.loc[fold_ids_full == fold, "PATID"].nunique())
            for fold in range(args.n_folds)
        ],
    }).to_csv(results_dir / "table1_cohort_folds.csv", index=False)
    pd.DataFrame([
        {
            "Strategy": spec["key"],
            "N_embeddings": features_cache[spec["key"]][0].shape[0],
            "Embedding_dim": features_cache[spec["key"]][0].shape[1],
            "Scope": spec["scope"],
        }
        for spec in specs
    ]).to_csv(results_dir / "table1b_embedding_attention_qc.csv", index=False)
    pd.DataFrame(pooled_rows).to_csv(results_dir / "table2_pooled_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(results_dir / "table2b_per_fold_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(
        results_dir / "table3_oof_confusion_matrix.csv", index=False,
    )
    pd.DataFrame(parameter_rows).to_csv(results_dir / "best_hyperparams.csv", index=False)
    pd.DataFrame(fold_selected_rows).to_csv(
        results_dir / "fold_selected_strategies.csv", index=False,
    )
    pd.DataFrame(oof_rows).to_csv(results_dir / "oof_predictions.csv", index=False)
    summary = {
        "evaluation_scope": "outer_cv",
        "task": "flat_multiclass",
        "folds_source": "data/folds.csv",
        "folds_sha256": FROZEN_FOLDS_SHA256,
        "class_order": list(MULTICLASS_ORDER),
        "class_labels": list(MULTICLASS_SHORT),
        "xgb_device": args.xgb_device,
        "n_encounters": len(cohort),
        "n_patients": int(cohort["PATID"].nunique()),
        "strategies": [spec["key"] for spec in specs],
        "trial_counts": trial_counts,
        "n_outer_folds": args.n_folds,
        "n_inner_folds": args.n_inner_folds,
        "bootstrap_n": args.bootstrap_n,
        "results_dir": str(results_dir),
        "d5_protocol": {
            "n_inner_folds": args.n_inner_folds,
            "inner_seed_rule": "random_state + outer_fold",
            "n_trials": trial_counts,
            "stage_objective": "macro_ovr_auroc",
            "threshold_source": "none",
            "strategy_selection": "inner_cv_per_outer_fold",
        },
    }
    (results_dir / "modeling_run_summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(pooled_rows)[[
        "Family", "Strategy", "Model", "N", "Macro OVR AUROC",
        "Macro OVR AUPRC", "Accuracy", "Macro F1",
    ]].to_string(index=False))
    print(f"\nSaved outer-CV model-evaluation artifacts to {results_dir}")


def main():
    args = parse_args()
    trial_counts = {"LR": args.n_trials_lr, "XGBoost": args.n_trials_xgboost}
    if any(value < 1 for value in trial_counts.values()):
        raise ValueError("All Optuna trial counts must be positive")
    if args.bootstrap_n < 1 or args.n_folds < 2:
        raise ValueError("bootstrap-n must be positive and n-folds must be at least 2")

    feature_dir = PROJECT_ROOT / "data" / "processed" / "feature" / "structured"
    labels_path = (
        PROJECT_ROOT / "data" / "processed" / "ground truth"
        / "ground_truth_labels.parquet"
    )
    embedding_root = PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
    results_dir = (
        Path(args.results_dir).expanduser().resolve()
        if args.results_dir
        else PROJECT_ROOT / "results" / "03_multiclass_prediction_clinicalbert"
    )
    outer_cv_run(args, results_dir, embedding_root, feature_dir, labels_path)


if __name__ == "__main__":
    main()
