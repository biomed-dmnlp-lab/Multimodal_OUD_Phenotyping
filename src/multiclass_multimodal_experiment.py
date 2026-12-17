"""Nested-CV runner for flat four-class structured/text fusion experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight

from multiclass_multimodal_fusion import (
    FoldPreprocessor,
    fit_neural,
    predict_neural,
    suggest_neural_params,
)
from oud_utils import (
    FROZEN_FOLDS_SHA256,
    MULTICLASS_ORDER,
    MULTICLASS_SHORT,
    align_outer_folds,
    load_multiclass_cohort,
)


MODEL_ORDER = ("M0-LR", "M0-XGB", "M1-LR", "M2-LR", "M3", "M4")
MODEL_LABELS = {
    "M0-LR": "M0 Structured only - LR",
    "M0-XGB": "M0 Structured only - XGBoost",
    "M1-LR": "M1 Text only - LR",
    "M2-LR": "M2 Simple concat - LR",
    "M3": "M3 Projected concat",
    "M4": "M4 Gated fusion",
}
# M0-XGB tunes on log loss: rank-only AUROC picked underfit lr~1e-3 models (scripts/archive/diagnostics/diag_xgboost_multiclass.py T7).
TUNE_OBJECTIVES = {
    model: "Neg multiclass log loss" if model == "M0-XGB" else "Macro OVR AUROC"
    for model in MODEL_ORDER
}
PROBABILITY_COLUMNS = [f"prob_{label}" for label in MULTICLASS_ORDER]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train M0-M4 fusion models for flat four-class classification",
    )
    parser.add_argument(
        "--embedding-variant", choices=["mean_mean", "full_attention"],
        default="full_attention",
    )
    parser.add_argument("--models", default=",".join(MODEL_ORDER))
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--n-outer-folds", type=int, default=5)
    parser.add_argument("--n-inner-folds", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--results-dir", default="")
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


def multiclass_log_loss(target, probability):
    probability = np.clip(probability, 1e-15, 1.0)
    return float(log_loss(
        target,
        probability / probability.sum(axis=1, keepdims=True),
        labels=np.arange(len(MULTICLASS_ORDER)),
    ))


def metric_values(target, probability):
    prediction = probability.argmax(axis=1)
    return {
        "Macro OVR AUROC": macro_ovr_auroc(target, probability),
        "Macro OVR AUPRC": macro_ovr_auprc(target, probability),
        "Accuracy": accuracy_score(target, prediction),
        "Balanced accuracy": balanced_accuracy_score(target, prediction),
        "Macro F1": f1_score(target, prediction, average="macro", zero_division=0),
        "Weighted F1": f1_score(
            target, prediction, average="weighted", zero_division=0,
        ),
        "Macro precision": precision_score(
            target, prediction, average="macro", zero_division=0,
        ),
        "Macro recall": recall_score(
            target, prediction, average="macro", zero_division=0,
        ),
    }


def load_experiment_data(project_root: Path, variant: str, n_outer_folds: int):
    feature_dir = project_root / "data" / "processed" / "feature" / "structured"
    labels_path = (
        project_root / "data" / "processed" / "ground truth"
        / "ground_truth_labels.parquet"
    )
    cohort, feature_columns = load_multiclass_cohort(feature_dir, labels_path)
    cohort["PATID"] = cohort["PATID"].astype(str)
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    structured = cohort[feature_columns].to_numpy(dtype=np.float32)
    cohort_ids = cohort["PATENCCSNID"].to_numpy()

    outer_root = (
        project_root / "data" / "processed" / "feature" / "note_embedding"
        / "clinicalbert_task_adapted_multiclass" / "outer_cv"
    )
    fold_text = {}
    for fold in range(n_outer_folds):
        embedding_path = (
            outer_root / f"fold_{fold}" / variant
            / f"encounter_embeddings_{variant}.parquet"
        )
        if not embedding_path.exists():
            raise FileNotFoundError(
                f"Missing fold-specific multiclass embeddings: {embedding_path}. "
                "Run scripts/models/note_clinicalbert_finetune/run_multiclass_outer_cv.py first."
            )
        embeddings = pd.read_parquet(embedding_path).copy()
        required = {"PATENCCSNID", "embedding_multiclass"}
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
        text = np.vstack(
            indexed.loc[cohort_ids, "embedding_multiclass"].to_numpy()
        ).astype(np.float32)
        if text.shape != (len(cohort), 768) or not np.isfinite(text).all():
            raise ValueError(f"Invalid multiclass embedding matrix at {embedding_path}: {text.shape}")
        fold_text[fold] = text
    return cohort, structured, fold_text


def prepare_linear(
    model_name, structured_train, text_train, structured_validation, text_validation,
):
    if model_name == "M1-LR":
        return (
            FoldPreprocessor.transform_text(text_train),
            FoldPreprocessor.transform_text(text_validation),
        )
    processor = FoldPreprocessor.fit(structured_train)
    train_structured = processor.transform_structured(structured_train)
    validation_structured = processor.transform_structured(structured_validation)
    if model_name == "M0-LR":
        return train_structured, validation_structured
    if model_name == "M2-LR":
        return (
            np.concatenate((
                train_structured, FoldPreprocessor.transform_text(text_train),
            ), axis=1),
            np.concatenate((
                validation_structured,
                FoldPreprocessor.transform_text(text_validation),
            ), axis=1),
        )
    raise ValueError(f"Unsupported linear model: {model_name}")


def suggest_params(trial, model_name):
    if model_name in {"M0-LR", "M1-LR", "M2-LR"}:
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["none", "balanced"],
            ),
        }
    if model_name == "M0-XGB":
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
    return suggest_neural_params(trial, model_name)


def fit_predict(
    model_name,
    params,
    structured_train,
    text_train,
    target_train,
    structured_validation,
    text_validation,
    target_validation,
    device,
    xgb_device,
    seed,
    epochs,
    patience,
    use_validation_for_early_stopping,
):
    if model_name in {"M0-LR", "M1-LR", "M2-LR"}:
        features_train, features_validation = prepare_linear(
            model_name,
            structured_train,
            text_train,
            structured_validation,
            text_validation,
        )
        model = LogisticRegression(
            C=params["C"],
            class_weight=None if params["class_weight"] == "none" else "balanced",
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        ).fit(features_train, target_train)
        return model.predict_proba(features_validation), None

    if model_name == "M0-XGB":
        imputer = SimpleImputer(strategy="median")
        features_train = imputer.fit_transform(structured_train)
        features_validation = imputer.transform(structured_validation)
        model_params = {
            key: value for key, value in params.items() if key != "balanced_weights"
        }
        fit_kwargs = {}
        if params.get("balanced_weights", False):
            fit_kwargs["sample_weight"] = compute_sample_weight(
                "balanced", target_train,
            )
        model = xgb.XGBClassifier(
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
        ).fit(features_train, target_train, **fit_kwargs)
        return model.predict_proba(features_validation), None

    processor = FoldPreprocessor.fit(structured_train)
    train_structured = processor.transform_structured(structured_train)
    train_text = processor.transform_text(text_train)
    validation_structured = processor.transform_structured(structured_validation)
    validation_text = processor.transform_text(text_validation)
    validation_kwargs = {}
    if use_validation_for_early_stopping:
        validation_kwargs = {
            "structured_validation": validation_structured,
            "text_validation": validation_text,
            "target_validation": target_validation,
            "patience": patience,
            "metric": macro_ovr_auroc,
        }
    model, _, best_epoch = fit_neural(
        model_name,
        train_structured,
        train_text,
        target_train,
        params,
        device,
        seed,
        epochs,
        num_classes=len(MULTICLASS_ORDER),
        **validation_kwargs,
    )
    return predict_neural(
        model, validation_structured, validation_text, device,
    ), best_epoch


def tune_and_predict_outer(
    model_name,
    structured,
    text,
    target,
    groups,
    train_indices,
    validation_indices,
    args,
    outer_fold,
    device,
):
    splitter = StratifiedGroupKFold(
        n_splits=args.n_inner_folds,
        shuffle=True,
        random_state=args.random_state + outer_fold,
    )
    inner_splits = list(splitter.split(
        np.zeros(len(train_indices)), target[train_indices], groups[train_indices],
    ))

    def objective(trial):
        params = suggest_params(trial, model_name)
        scores = []
        best_epochs = []
        for inner_fold, (inner_train_local, inner_validation_local) in enumerate(inner_splits):
            inner_train = train_indices[inner_train_local]
            inner_validation = train_indices[inner_validation_local]
            probability, best_epoch = fit_predict(
                model_name,
                params,
                structured[inner_train],
                text[inner_train],
                target[inner_train],
                structured[inner_validation],
                text[inner_validation],
                target[inner_validation],
                device,
                args.xgb_device,
                args.random_state + outer_fold * 100 + inner_fold,
                args.max_epochs,
                args.patience,
                use_validation_for_early_stopping=model_name in {"M3", "M4"},
            )
            if model_name == "M0-XGB":
                scores.append(-multiclass_log_loss(target[inner_validation], probability))
                continue
            score = macro_ovr_auroc(target[inner_validation], probability)
            if np.isfinite(score):
                scores.append(score)
            if best_epoch is not None:
                best_epochs.append(best_epoch)
        if not scores:
            raise optuna.TrialPruned("No inner fold contained all four classes")
        if best_epochs:
            trial.set_user_attr("best_epochs", best_epochs)
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.random_state + outer_fold),
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    selected_epochs = args.max_epochs
    if model_name in {"M3", "M4"}:
        selected_epochs = max(1, int(np.median(
            study.best_trial.user_attrs.get("best_epochs", [args.max_epochs])
        )))
    probability, _ = fit_predict(
        model_name,
        study.best_params,
        structured[train_indices],
        text[train_indices],
        target[train_indices],
        structured[validation_indices],
        text[validation_indices],
        target[validation_indices],
        device,
        args.xgb_device,
        args.random_state + outer_fold,
        selected_epochs,
        args.patience,
        use_validation_for_early_stopping=False,
    )
    return probability, study.best_params, study.best_value, (
        selected_epochs if model_name in {"M3", "M4"} else None
    )


def group_bootstrap(target, probability, groups, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    positions = {group: np.where(groups == group)[0] for group in unique_groups}
    rows = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, len(unique_groups), replace=True)
        indices = np.concatenate([positions[group] for group in sampled_groups])
        metrics = metric_values(target[indices], probability[indices])
        if np.isfinite(metrics["Macro OVR AUROC"]):
            rows.append(metrics)
    if not rows:
        raise RuntimeError("No valid patient bootstrap samples")
    return pd.DataFrame(rows)


def run(project_root: Path):
    args = parse_args()
    if args.n_trials < 1 or args.n_inner_folds < 2 or args.bootstrap_n < 1:
        raise ValueError("n-trials/bootstrap-n must be positive and n-inner-folds >= 2")
    selected_models = tuple(
        model.strip() for model in args.models.split(",") if model.strip()
    )
    unknown = set(selected_models).difference(MODEL_ORDER)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")

    cohort, structured, fold_text = load_experiment_data(
        project_root, args.embedding_variant, args.n_outer_folds,
    )
    target = cohort["class_id"].to_numpy()
    groups = cohort["PATID"].to_numpy()
    fold_ids = align_outer_folds(cohort["PATENCCSNID"], project_root=project_root)
    if set(fold_ids) != set(range(args.n_outer_folds)):
        raise ValueError(
            f"folds.csv does not populate every outer fold: {sorted(set(fold_ids))}"
        )
    folds = [
        (np.where(fold_ids != fold)[0], np.where(fold_ids == fold)[0])
        for fold in range(args.n_outer_folds)
    ]
    if pd.DataFrame({"PATID": groups, "fold": fold_ids}).groupby(
        "PATID"
    )["fold"].nunique().max() != 1:
        raise ValueError("A patient crosses outer folds in folds.csv")

    print(
        f"Task=flat_multiclass | cohort={len(cohort)} encounters/"
        f"{cohort.PATID.nunique()} patients | structured={structured.shape[1]} "
        f"| text={fold_text[0].shape[1]} | variant={args.embedding_variant} | scope=outer_cv"
    )
    print(cohort["multiclass_label"].value_counts().reindex(MULTICLASS_ORDER).to_string())
    if args.dry_run:
        print("Dry run complete: cohort, folds, structured features, and embeddings validated.")
        return

    results_dir = (
        Path(args.results_dir).expanduser().resolve()
        if args.results_dir
        else project_root / "results" / "05_multiclass_multimodal_fusion"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_rows = []
    parameter_rows = []

    for model_name in selected_models:
        print(f"\n{MODEL_LABELS[model_name]} | tune={TUNE_OBJECTIVES[model_name]}")
        for outer_fold, (train_indices, validation_indices) in enumerate(folds):
            text = fold_text[outer_fold]
            probability, params, tune_score, selected_epochs = tune_and_predict_outer(
                model_name,
                structured,
                text,
                target,
                groups,
                train_indices,
                validation_indices,
                args,
                outer_fold,
                device,
            )
            parameter_rows.append({
                "model": model_name,
                "outer_fold": outer_fold,
                "objective": TUNE_OBJECTIVES[model_name],
                "inner_cv_score": tune_score,
                "selected_epochs": selected_epochs,
                "params_json": json.dumps(params, sort_keys=True),
            })
            prediction = probability.argmax(axis=1)
            for local_position, position in enumerate(validation_indices):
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
        model_groups = frame["PATID"].to_numpy()
        metrics = metric_values(model_target, probability)
        bootstrap = group_bootstrap(
            model_target, probability, model_groups, args.bootstrap_n,
            args.random_state,
        )
        pooled_rows.append({
            "model": model_name,
            "label": MODEL_LABELS[model_name],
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

    pd.DataFrame(pooled_rows).to_csv(results_dir / "pooled_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(results_dir / "per_fold_metrics.csv", index=False)
    oof.to_csv(results_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(
        results_dir / "best_hyperparameters.csv", index=False,
    )
    pd.DataFrame(confusion_rows).to_csv(
        results_dir / "confusion_matrix.csv", index=False,
    )
    run_summary = {
        "task": "flat_multiclass",
        "class_order": list(MULTICLASS_ORDER),
        "class_labels": list(MULTICLASS_SHORT),
        "evaluation_scope": "outer_cv",
        "folds_source": "data/folds.csv",
        "folds_sha256": FROZEN_FOLDS_SHA256,
        "embedding_variant": args.embedding_variant,
        "models": list(selected_models),
        "n_encounters": len(cohort),
        "n_patients": int(cohort.PATID.nunique()),
        "n_outer_folds": args.n_outer_folds,
        "n_inner_folds": args.n_inner_folds,
        "n_trials": args.n_trials,
        "device": str(device),
        "d5_protocol": {
            "n_inner_folds": args.n_inner_folds,
            "inner_seed_rule": "random_state + outer_fold",
            "n_trials": args.n_trials,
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
