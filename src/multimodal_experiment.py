"""Nested-CV runner for structured/text fusion experiments M0 through M4."""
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
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from multimodal_fusion import (
    FoldPreprocessor,
    fit_neural,
    predict_neural,
    suggest_neural_params,
)
from oud_utils import (
    FROZEN_FOLDS_SHA256,
    align_outer_folds,
    load_hierarchical_cohort,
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
STAGES = {
    "S1": {"target": "Y1", "parent": None, "objective": "AUPRC"},
    "S2": {"target": "Y2", "parent": "Y1", "objective": "AUPRC"},
    "S3": {"target": "Y3", "parent": "Y2", "objective": "AUPRC"},
}


def parse_args(task: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Train M0-M4 multimodal fusion models for the {task} task"
    )
    parser.add_argument("--embedding-variant", choices=["mean_mean", "full_attention"], default="full_attention")
    parser.add_argument("--models", default=",".join(MODEL_ORDER))
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--n-outer-folds", type=int, default=5)
    parser.add_argument("--n-inner-folds", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--results-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _embedding_path(
    project_root: Path,
    task: str,
    variant: str,
    outer_fold: int | None,
) -> Path:
    embedding_root = project_root / "data" / "processed" / "feature" / "note_embedding"
    if task == "binary":
        root = embedding_root / "clinicalbert_task_adapted_binary" / "development_global"
    elif outer_fold is None:
        root = embedding_root / "clinicalbert_task_adapted_multilabel" / "development_global"
    else:
        root = embedding_root / "clinicalbert_task_adapted_multilabel" / "outer_cv" / f"fold_{outer_fold}"
    return root / variant / f"encounter_embeddings_{variant}.parquet"


def _load_aligned_embeddings(
    path: Path,
    cohort_ids: np.ndarray,
    task: str,
) -> dict[str, np.ndarray]:
    frame = pd.read_parquet(path).copy()
    columns = {"S1": "embedding_y1"}
    if task == "multilabel":
        columns.update(S2="embedding_y2", S3="embedding_y2")
    required = {"PATENCCSNID", *columns.values()}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["PATENCCSNID"] = frame["PATENCCSNID"].astype(str)
    if frame["PATENCCSNID"].duplicated().any():
        raise ValueError(f"Duplicate encounter IDs in {path}")
    indexed = frame.set_index("PATENCCSNID")
    missing_ids = set(cohort_ids).difference(indexed.index)
    if missing_ids:
        raise ValueError(f"{path} lacks {len(missing_ids)} cohort encounters")
    arrays = {
        stage: np.vstack(indexed.loc[cohort_ids, column].to_numpy()).astype(np.float32)
        for stage, column in columns.items()
    }
    if any(array.shape[1] != 768 or not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError(f"Invalid 768-D embedding values in {path}")
    return arrays


def load_experiment_data(project_root: Path, task: str, variant: str, n_outer_folds: int):
    feature_dir = project_root / "data" / "processed" / "feature" / "structured"
    labels_path = project_root / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv"
    cohort, feature_columns = load_hierarchical_cohort(feature_dir, labels_path)
    cohort["PATID"] = cohort["PATID"].astype(str)
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    cohort_ids = cohort["PATENCCSNID"].to_numpy()
    structured = cohort[feature_columns].to_numpy(dtype=np.float32)

    fold_text = {}
    if task == "binary":
        path = _embedding_path(project_root, task, variant, None)
        shared = _load_aligned_embeddings(path, cohort_ids, task)
        fold_text = {fold: shared for fold in range(n_outer_folds)}
    else:
        for fold in range(n_outer_folds):
            path = _embedding_path(project_root, task, variant, fold)
            fold_text[fold] = _load_aligned_embeddings(path, cohort_ids, task)
    return cohort, structured, fold_text


def outer_fold_ids(project_root: Path, cohort: pd.DataFrame, task: str, n_folds: int, seed: int):
    folds = align_outer_folds(cohort["PATENCCSNID"], project_root=project_root)
    if set(folds) != set(range(n_folds)):
        raise ValueError(
            f"data/folds.csv does not populate every outer fold: {sorted(set(folds))}"
        )
    return folds


def _stage_arrays(cohort: pd.DataFrame, stage: str):
    config = STAGES[stage]
    target_values = cohort[config["target"]]
    eligible = target_values.notna().to_numpy()
    if config["parent"] is not None:
        eligible &= cohort[config["parent"]].eq(1).to_numpy()
    target = target_values.fillna(0).to_numpy(dtype=int)
    return target, eligible


def _score_function(name: str):
    if name == "AUROC":
        return roc_auc_score
    if name == "AUPRC":
        return average_precision_score
    raise ValueError(f"Unknown objective: {name}")


def _safe_score(metric, target: np.ndarray, probability: np.ndarray) -> float:
    if len(target) == 0 or len(np.unique(target)) < 2:
        return np.nan
    return float(metric(target, probability))


def _inner_splits(target: np.ndarray, groups: np.ndarray, n_folds: int, seed: int):
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(target)), target, groups))


def _lr_params(trial) -> dict:
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def _xgb_params(trial, stage: str) -> dict:
    # Same space as structured baseline 02 (scripts/archive/diagnostics/diag_xgboost_multiclass.py T7); S3 has 14 positives.
    max_depth_hi = 4 if stage == "S3" else 10
    n_estimators_hi = 300 if stage == "S3" else 1000
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, n_estimators_hi),
        "max_depth": trial.suggest_int("max_depth", 2, max_depth_hi),
        "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.3, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-6, 5.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
    }


def _prepare_linear(
    model_name: str,
    structured_train: np.ndarray,
    text_train: np.ndarray,
    structured_validation: np.ndarray,
    text_validation: np.ndarray,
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
            np.concatenate((train_structured, FoldPreprocessor.transform_text(text_train)), axis=1),
            np.concatenate((validation_structured, FoldPreprocessor.transform_text(text_validation)), axis=1),
        )
    raise ValueError(f"Unsupported linear model: {model_name}")


def _fit_predict_outer(
    model_name: str,
    structured: np.ndarray,
    text: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    train_indices: np.ndarray,
    score_indices: np.ndarray,
    args: argparse.Namespace,
    stage: str,
    outer_fold: int,
    device: torch.device,
):
    # score_indices covers ALL held-out encounters; training stays eligible-only.
    objective_name = STAGES[stage]["objective"]
    # M0-XGB tunes on log loss (rank-only objectives picked underfit models); stage metric still recorded.
    tune_logloss = model_name == "M0-XGB"
    metric = _score_function(objective_name)
    inner = _inner_splits(
        target[train_indices], groups[train_indices], args.n_inner_folds,
        args.random_state + outer_fold,
    )

    def objective(trial):
        if model_name in {"M0-LR", "M1-LR", "M2-LR"}:
            params = _lr_params(trial)
        elif model_name == "M0-XGB":
            params = _xgb_params(trial, stage)
        else:
            params = suggest_neural_params(trial, model_name)
        scores = []
        losses = []
        best_epochs = []
        inner_targets = []
        inner_probs = []
        for inner_fold, (inner_train_local, inner_validation_local) in enumerate(inner):
            inner_train = train_indices[inner_train_local]
            inner_validation = train_indices[inner_validation_local]
            if len(np.unique(target[inner_validation])) < 2:
                continue
            if model_name in {"M0-LR", "M1-LR", "M2-LR"}:
                features_train, features_validation = _prepare_linear(
                    model_name,
                    structured[inner_train], text[inner_train],
                    structured[inner_validation], text[inner_validation],
                )
                model = LogisticRegression(
                    **params, solver="liblinear", max_iter=3000,
                    random_state=args.random_state,
                ).fit(features_train, target[inner_train])
                probability = model.predict_proba(features_validation)[:, 1]
            elif model_name == "M0-XGB":
                imputer = SimpleImputer(strategy="median")
                features_train = imputer.fit_transform(structured[inner_train])
                features_validation = imputer.transform(structured[inner_validation])
                model = xgb.XGBClassifier(
                    **params, objective="binary:logistic", eval_metric="logloss",
                    tree_method="hist", device=args.xgb_device,
                    random_state=args.random_state,
                    # Single thread is fastest at n~600 and keeps results thread-count independent.
                    n_jobs=1,
                    verbosity=0,
                ).fit(features_train, target[inner_train])
                probability = model.predict_proba(features_validation)[:, 1]
            else:
                processor = FoldPreprocessor.fit(structured[inner_train])
                model, _, best_epoch = fit_neural(
                    model_name,
                    processor.transform_structured(structured[inner_train]),
                    processor.transform_text(text[inner_train]),
                    target[inner_train], params, device,
                    args.random_state + outer_fold * 100 + inner_fold,
                    args.max_epochs,
                    processor.transform_structured(structured[inner_validation]),
                    processor.transform_text(text[inner_validation]),
                    target[inner_validation], args.patience, metric,
                )
                probability = predict_neural(
                    model,
                    processor.transform_structured(structured[inner_validation]),
                    processor.transform_text(text[inner_validation]),
                    device,
                )
                best_epochs.append(best_epoch)
            inner_targets.append(target[inner_validation].tolist())
            inner_probs.append(probability.tolist())
            score = _safe_score(metric, target[inner_validation], probability)
            if np.isfinite(score):
                scores.append(score)
                if tune_logloss:
                    losses.append(log_loss(target[inner_validation], probability, labels=[0, 1]))
        if not scores:
            raise optuna.TrialPruned("No inner validation fold had both classes")
        if best_epochs:
            trial.set_user_attr("best_epochs", best_epochs)
        trial.set_user_attr(
            "inner_val_target", [item for sub in inner_targets for item in sub],
        )
        trial.set_user_attr(
            "inner_val_prob", [item for sub in inner_probs for item in sub],
        )
        trial.set_user_attr("inner_score", float(np.mean(scores)))
        return -float(np.mean(losses)) if tune_logloss else float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.random_state + outer_fold),
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    params = dict(study.best_params)

    if model_name in {"M0-LR", "M1-LR", "M2-LR"}:
        features_train, features_score = _prepare_linear(
            model_name,
            structured[train_indices], text[train_indices],
            structured[score_indices], text[score_indices],
        )
        model = LogisticRegression(
            **params, solver="liblinear", max_iter=3000,
            random_state=args.random_state,
        ).fit(features_train, target[train_indices])
        probability = model.predict_proba(features_score)[:, 1]
        selected_epochs = None
    elif model_name == "M0-XGB":
        imputer = SimpleImputer(strategy="median")
        features_train = imputer.fit_transform(structured[train_indices])
        features_score = imputer.transform(structured[score_indices])
        model = xgb.XGBClassifier(
            **params, objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", device=args.xgb_device,
            random_state=args.random_state,
            n_jobs=1,
            verbosity=0,
        ).fit(features_train, target[train_indices])
        probability = model.predict_proba(features_score)[:, 1]
        selected_epochs = None
    else:
        best_epochs = study.best_trial.user_attrs.get("best_epochs", [args.max_epochs])
        selected_epochs = max(1, int(np.median(best_epochs)))
        processor = FoldPreprocessor.fit(structured[train_indices])
        model, _, _ = fit_neural(
            model_name,
            processor.transform_structured(structured[train_indices]),
            processor.transform_text(text[train_indices]),
            target[train_indices], params, device,
            args.random_state + outer_fold, selected_epochs,
        )
        probability = predict_neural(
            model,
            processor.transform_structured(structured[score_indices]),
            processor.transform_text(text[score_indices]),
            device,
        )
    inner_val_target = np.array(
        study.best_trial.user_attrs.get("inner_val_target", []), dtype=int,
    )
    inner_val_prob = np.array(
        study.best_trial.user_attrs.get("inner_val_prob", []), dtype=float,
    )
    threshold = (
        _best_f1_threshold(inner_val_target, inner_val_prob)
        if inner_val_target.size and len(np.unique(inner_val_target)) >= 2
        else 0.5
    )
    return (
        probability, params, float(study.best_value),
        study.best_trial.user_attrs["inner_score"], selected_epochs, threshold,
    )


def _best_f1_threshold(target: np.ndarray, probability: np.ndarray) -> float:
    thresholds = np.arange(0.05, 0.951, 0.01)
    scores = [f1_score(target, probability >= threshold, zero_division=0) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def _group_bootstrap(
    target: np.ndarray,
    probability: np.ndarray,
    groups: np.ndarray,
    metric,
    n_bootstrap: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    positions = {group: np.where(groups == group)[0] for group in unique_groups}
    values = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_groups, len(unique_groups), replace=True)
        indices = np.concatenate([positions[group] for group in sampled])
        score = _safe_score(metric, target[indices], probability[indices])
        if np.isfinite(score):
            values.append(score)
    return np.quantile(values, [0.025, 0.975]) if values else (np.nan, np.nan)


def _summarize(oof: pd.DataFrame, bootstrap_n: int, seed: int):
    summary_rows = []
    fold_rows = []
    for (stage, model_name), frame in oof.groupby(["stage", "model"], sort=False):
        target = frame["target"].to_numpy(dtype=int)
        probability = frame["probability"].to_numpy(dtype=float)
        thresholds_row = frame["threshold"].to_numpy(dtype=float)
        groups = frame["PATID"].to_numpy()
        # Per-row threshold is fold-specific and comes from inner-CV F1 sweep (D5).
        prediction = probability >= thresholds_row
        auroc = roc_auc_score(target, probability)
        auprc = average_precision_score(target, probability)
        auroc_ci = _group_bootstrap(target, probability, groups, roc_auc_score, bootstrap_n, seed)
        auprc_ci = _group_bootstrap(
            target, probability, groups, average_precision_score, bootstrap_n, seed
        )
        fold_thresholds = (
            frame.groupby("outer_fold")["threshold"].first().sort_index().tolist()
        )
        summary_rows.append({
            "stage": stage,
            "model": model_name,
            "label": MODEL_LABELS[model_name],
            "n": len(frame),
            "positives": int(target.sum()),
            "prevalence": float(target.mean()),
            "AUROC": auroc,
            "AUROC_lo": float(auroc_ci[0]),
            "AUROC_hi": float(auroc_ci[1]),
            "AUPRC": auprc,
            "AUPRC_lo": float(auprc_ci[0]),
            "AUPRC_hi": float(auprc_ci[1]),
            "fold_thresholds": json.dumps(fold_thresholds),
            "mean_threshold": float(np.mean(fold_thresholds)),
            "F1": f1_score(target, prediction, zero_division=0),
            "precision": precision_score(target, prediction, zero_division=0),
            "recall": recall_score(target, prediction, zero_division=0),
        })
        for fold, fold_frame in frame.groupby("outer_fold"):
            fold_target = fold_frame["target"].to_numpy(dtype=int)
            fold_probability = fold_frame["probability"].to_numpy(dtype=float)
            fold_threshold = float(fold_frame["threshold"].iloc[0])
            fold_prediction = fold_probability >= fold_threshold
            fold_rows.append({
                "stage": stage,
                "model": model_name,
                "outer_fold": int(fold),
                "n": len(fold_frame),
                "positives": int(fold_target.sum()),
                "threshold": fold_threshold,
                "AUROC": _safe_score(roc_auc_score, fold_target, fold_probability),
                "AUPRC": _safe_score(average_precision_score, fold_target, fold_probability),
                "F1": f1_score(fold_target, fold_prediction, zero_division=0),
                "precision": precision_score(fold_target, fold_prediction, zero_division=0),
                "recall": recall_score(fold_target, fold_prediction, zero_division=0),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def run(task: str, project_root: Path) -> None:
    args = parse_args(task)
    if args.n_trials < 1 or args.n_inner_folds < 2 or args.bootstrap_n < 1:
        raise ValueError("n-trials/bootstrap-n must be positive and n-inner-folds >= 2")
    selected_models = tuple(model.strip() for model in args.models.split(",") if model.strip())
    unknown = set(selected_models).difference(MODEL_ORDER)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    stages = ("S1",) if task == "binary" else tuple(STAGES)
    cohort, structured, fold_text = load_experiment_data(
        project_root, task, args.embedding_variant, args.n_outer_folds
    )
    fold_ids = outer_fold_ids(
        project_root, cohort, task, args.n_outer_folds, args.random_state
    )
    patient_fold_counts = (
        pd.DataFrame({"PATID": cohort["PATID"].to_numpy(), "fold": fold_ids})
        .groupby("PATID")["fold"]
        .nunique()
    )
    if patient_fold_counts.max() != 1:
        raise ValueError("A patient crosses outer folds")
    print(
        f"Task={task} | cohort={len(cohort)} encounters/{cohort.PATID.nunique()} patients "
        f"| structured={structured.shape[1]} | text=768 | variant={args.embedding_variant}"
    )
    for stage in stages:
        target, eligible = _stage_arrays(cohort, stage)
        print(f"{stage}: n={eligible.sum()} positives={target[eligible].sum()}")
    if args.dry_run:
        print("Dry run complete: cohort, folds, features, and embeddings validated.")
        return

    results_dir = (
        Path(args.results_dir).expanduser().resolve()
        if args.results_dir
        else project_root / "results" / (
            "05_binary_multimodal_fusion" if task == "binary" else "06_multilabel_multimodal_fusion"
        )
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_rows = []
    parameter_rows = []
    cascade_records: dict = {}

    for stage in stages:
        target, eligible = _stage_arrays(cohort, stage)
        objective_name = STAGES[stage]["objective"]
        for model_name in selected_models:
            tune_name = "neg_log_loss" if model_name == "M0-XGB" else objective_name
            print(f"\n{stage} | {MODEL_LABELS[model_name]} | tune={tune_name}")
            for outer_fold in range(args.n_outer_folds):
                train_indices = np.where((fold_ids != outer_fold) & eligible)[0]
                score_indices = np.where(fold_ids == outer_fold)[0]
                eligible_mask = eligible[score_indices]
                text = fold_text[outer_fold][stage]
                (
                    probability, params, tune_score, inner_score, selected_epochs, threshold,
                ) = _fit_predict_outer(
                    model_name, structured, text, target, cohort["PATID"].to_numpy(),
                    train_indices, score_indices, args, stage, outer_fold, device,
                )
                print(
                    f"  fold={outer_fold} n_scored={len(score_indices)} "
                    f"n_eligible={int(eligible_mask.sum())} tune={tune_score:.3f} "
                    f"inner_{objective_name}={inner_score:.3f} thr={threshold:.2f}"
                )
                parameter_rows.append({
                    "stage": stage,
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "objective": tune_name,
                    "tune_score": tune_score,
                    "inner_cv_score": inner_score,
                    "selected_epochs": selected_epochs,
                    "threshold": float(threshold),
                    "params_json": json.dumps(params, sort_keys=True),
                })
                for local_position, position in enumerate(score_indices):
                    prob = float(probability[local_position])
                    is_eligible = bool(eligible_mask[local_position])
                    if is_eligible:
                        oof_rows.append({
                            "PATID": cohort.iloc[position]["PATID"],
                            "PATENCCSNID": cohort.iloc[position]["PATENCCSNID"],
                            "outer_fold": outer_fold,
                            "stage": stage,
                            "model": model_name,
                            "target": int(target[position]),
                            "probability": prob,
                            "threshold": float(threshold),
                        })
                    entry = cascade_records.setdefault(
                        (model_name, int(position)),
                        {
                            "PATID": cohort.iloc[position]["PATID"],
                            "PATENCCSNID": cohort.iloc[position]["PATENCCSNID"],
                            "outer_fold": int(outer_fold),
                            "model": model_name,
                        },
                    )
                    entry[f"prob_{stage}"] = prob
                    entry[f"eligible_{stage}"] = is_eligible

    oof = pd.DataFrame(oof_rows)
    expected = sum(int(_stage_arrays(cohort, stage)[1].sum()) for stage in stages) * len(selected_models)
    if len(oof) != expected or oof["probability"].isna().any():
        raise RuntimeError(f"Incomplete OOF predictions: expected {expected}, got {len(oof)}")
    summary, per_fold = _summarize(oof, args.bootstrap_n, args.random_state)
    summary = summary.sort_values(["stage", "AUROC", "AUPRC"], ascending=[True, False, False])
    oof.to_csv(results_dir / "oof_predictions.csv", index=False)
    summary.to_csv(results_dir / "pooled_metrics.csv", index=False)
    per_fold.to_csv(results_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(results_dir / "best_hyperparameters.csv", index=False)

    if task == "multilabel":
        y1_full = cohort["Y1"].fillna(0).to_numpy(dtype=int)
        y2_full = cohort["Y2"].fillna(0).to_numpy(dtype=int)
        y3_full = cohort["Y3"].fillna(0).to_numpy(dtype=int)
        cascade_rows = []
        for (model_name, position), entry in cascade_records.items():
            missing = [key for key in ("prob_S1", "prob_S2", "prob_S3") if key not in entry]
            if missing:
                raise RuntimeError(
                    f"Missing cascade stage(s) {missing} for {model_name}/position {position}"
                )
            p1, p2, p3 = entry["prob_S1"], entry["prob_S2"], entry["prob_S3"]
            y1 = int(y1_full[position])
            y2 = int(y2_full[position])
            y3 = int(y3_full[position])
            for task_name, prob_value, target_value in (
                ("S1_related", p1, y1),
                ("cascade_overdose", p1 * p2, y1 * y2),
                ("cascade_intentional", p1 * p2 * p3, y1 * y2 * y3),
            ):
                cascade_rows.append({
                    "PATID": entry["PATID"],
                    "PATENCCSNID": entry["PATENCCSNID"],
                    "outer_fold": entry["outer_fold"],
                    "strategy": args.embedding_variant,
                    "model": model_name,
                    "task": task_name,
                    "y_true": int(target_value),
                    "eligible": True,
                    "probability": float(prob_value),
                })
        cascade_df = pd.DataFrame(cascade_rows)
        # Cascade thresholds are intentionally not derived here: doing so on the
        # pooled OOF would reintroduce the selective-leak pattern D5 forbids.
        # Downstream analyses that need a decision boundary should apply the
        # per-fold stage thresholds recorded in per_fold_metrics.csv.
        cascade_df.to_csv(results_dir / "cascade_oof_predictions.csv", index=False)
    run_summary = {
        "task": task,
        "evaluation_scope": "development_global" if task == "binary" else "outer_cv",
        "folds_source": "data/folds.csv",
        "folds_sha256": FROZEN_FOLDS_SHA256,
        "embedding_variant": args.embedding_variant,
        "models": list(selected_models),
        "stages": list(stages),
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
            "stage_objective": {stage: STAGES[stage]["objective"] for stage in stages},
            "m0_xgb_objective": "neg_log_loss",
            "threshold_source": "per_fold_inner_cv",
        },
    }
    (results_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print("\nPooled OOF metrics")
    print(summary[["stage", "label", "n", "positives", "AUROC", "AUPRC", "F1"]].to_string(index=False))
    print(f"\nSaved artifacts to {results_dir}")