"""Train hierarchical multilabel (S1/S2/S3) structured-feature baselines.

Ported from `notebooks/02_structured_features_multilabel_baseline.ipynb`. The
split protocol, Optuna budgets, model factories, and evaluation artefacts are
intentionally identical to the notebook so numbers are reproducible when this
runner is used as a headless replacement.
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
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from oud_utils import (  # noqa: E402
    FROZEN_FOLDS_SHA256,
    GROUP_ORDER,
    GROUP_SHORT,
    align_outer_folds,
    load_hierarchical_cohort,
)


DEFAULT_FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "feature" / "structured"
DEFAULT_GT_PATH = PROJECT_ROOT / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv"
DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT / "results" / "02_structured_features_multilabel_baseline"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train hierarchical structured multilabel baselines (S1/S2/S3)",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-inner-folds", type=int, default=3)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cpu")
    # Cap per-process CPU threads; -1 oversubscribes when several jobs share the host.
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR))
    parser.add_argument("--gt-path", default=str(DEFAULT_GT_PATH))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def cv_score(model_fn, X, y, folds, metric_fn, mask=None):
    scores = []
    for tr, va in folds:
        if mask is not None:
            tr = tr[mask[tr]]
            va_eval = va[mask[va]]
        else:
            va_eval = va
        if (
            len(np.unique(y[tr])) < 2
            or len(va_eval) == 0
            or len(np.unique(y[va_eval])) < 2
        ):
            continue
        model = model_fn().fit(X[tr], y[tr])
        prob = model.predict_proba(X[va_eval])[:, 1]
        scores.append(metric_fn(y[va_eval], prob))
    return float(np.mean(scores)) if scores else 0.0


def run_oof(model_fn, X, y, folds, mask=None):
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        if mask is not None:
            tr = tr[mask[tr]]
        if len(tr) == 0 or len(np.unique(y[tr])) < 2:
            continue
        model = model_fn().fit(X[tr], y[tr])
        oof[va] = model.predict_proba(X[va])[:, 1]
    return oof


def best_f1_threshold(y_true, y_prob, step=0.01):
    thresholds = np.arange(0.05, 0.95, step)
    scores = [
        f1_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
        for threshold in thresholds
    ]
    return float(round(thresholds[int(np.argmax(scores))], 2))


def evaluate(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AUROC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Prec": precision_score(y_true, y_pred, zero_division=0),
        "Rec": recall_score(y_true, y_pred, zero_division=0),
    }


def bootstrap_ci(y, prob, groups, metric_fn, n, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}
    scores = []
    for _ in range(n):
        picks = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_indices[g] for g in picks])
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(metric_fn(y[idx], prob[idx]))
    if not scores:
        return np.nan, np.nan, np.nan
    arr = np.asarray(scores)
    return float(arr.mean()), float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2))


def per_fold_metrics(y, prob, fold_id, threshold, mask=None):
    if mask is None:
        mask = np.ones_like(y, dtype=bool)
    rows = []
    for k in sorted(np.unique(fold_id)):
        m = (fold_id == k) & mask & ~np.isnan(prob)
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            rows.append({"fold": int(k), "AUROC": np.nan, "AUPRC": np.nan, "F1": np.nan})
            continue
        rows.append({
            "fold": int(k),
            "AUROC": roc_auc_score(y[m], prob[m]),
            "AUPRC": average_precision_score(y[m], prob[m]),
            "F1": f1_score(y[m], (prob[m] >= threshold).astype(int), zero_division=0),
        })
    out = pd.DataFrame(rows)
    summary = {"fold": "mean±SD"}
    for col in ("AUROC", "AUPRC", "F1"):
        values = out[col].dropna()
        summary[col] = f"{values.mean():.3f}±{values.std():.3f}" if len(values) else "nan"
    out.loc[len(out)] = summary
    return out


def lr_factory(params, random_state, n_jobs=-1):
    return lambda: LogisticRegression(
        C=params["C"],
        penalty=params["penalty"],
        class_weight=(None if params["class_weight"] == "none" else params["class_weight"]),
        solver="saga",
        max_iter=2000,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def xgb_factory(params, random_state, xgb_device, n_jobs=-1):
    return lambda: xgb.XGBClassifier(
        **params,
        eval_metric="auc",
        tree_method="hist",
        device=xgb_device,
        random_state=random_state,
        # Single thread is fastest at n~600 and keeps results thread-count independent.
        n_jobs=1,
        verbosity=0,
    )


def rf_factory(params, random_state, n_jobs=-1):
    class_weight = params.get("class_weight", "none")
    kwargs = {k: v for k, v in params.items() if k != "class_weight"}
    return lambda: RandomForestClassifier(
        **kwargs,
        class_weight=(None if class_weight == "none" else class_weight),
        random_state=random_state,
        n_jobs=n_jobs,
    )


def _stage_summary(stage, oof_dict, y, mask, groups, fold_id, tune_map, args):
    ok = mask & ~np.isnan(list(oof_dict.values())[0])
    y_ok = y[ok]
    groups_ok = groups[ok]
    rows, per_fold = [], []
    for name, prob in oof_dict.items():
        prob_ok = prob[ok]
        threshold = best_f1_threshold(y_ok, prob_ok)
        pooled = evaluate(y_ok, prob_ok, threshold)
        au = bootstrap_ci(y_ok, prob_ok, groups_ok, roc_auc_score, args.bootstrap_n, args.random_state)
        ap = bootstrap_ci(y_ok, prob_ok, groups_ok, average_precision_score, args.bootstrap_n, args.random_state)
        pf = per_fold_metrics(y, prob, fold_id, threshold, mask=mask)
        pf["Model"] = name
        pf["Stage"] = stage
        rows.append({
            "Stage": stage,
            "Model": name,
            "N": int(ok.sum()),
            "Pos": int(y_ok.sum()),
            "Tune metric": tune_map[name][0],
            "Tune score": round(tune_map[name][1], 4),
            "Threshold": threshold,
            "AUROC mean±SD": pf.loc[pf.fold == "mean±SD", "AUROC"].values[0],
            "AUPRC mean±SD": pf.loc[pf.fold == "mean±SD", "AUPRC"].values[0],
            "F1 mean±SD": pf.loc[pf.fold == "mean±SD", "F1"].values[0],
            "Pooled AUROC": round(pooled["AUROC"], 3),
            "AUROC 95%CI": f"[{au[1]:.3f}, {au[2]:.3f}]",
            "Pooled AUPRC": round(pooled["AUPRC"], 3),
            "AUPRC 95%CI": f"[{ap[1]:.3f}, {ap[2]:.3f}]",
            "Pooled F1": round(pooled["F1"], 3),
            "Prec": round(pooled["Prec"], 3),
            "Rec": round(pooled["Rec"], 3),
        })
        per_fold.append(pf)
    return pd.DataFrame(rows), pd.concat(per_fold, ignore_index=True)


def _suggest_params(trial, model_name: str, stage: str):
    if model_name == "LR":
        return dict(
            C=trial.suggest_float("C", 1e-3, 1e2, log=True),
            class_weight=trial.suggest_categorical("class_weight", ["none", "balanced"]),
            penalty=trial.suggest_categorical("penalty", ["l1", "l2"]),
        )
    if model_name == "XGBoost":
        # scale_pos_weight stays at 1 so probabilities keep one scale across folds.
        max_depth_hi = 4 if stage == "S3" else 10
        n_estimators_hi = 300 if stage == "S3" else 1000
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 100, n_estimators_hi),
            max_depth=trial.suggest_int("max_depth", 2, max_depth_hi),
            learning_rate=trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            min_child_weight=trial.suggest_float("min_child_weight", 0.1, 10.0, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 1.0),
            colsample_bynode=trial.suggest_float("colsample_bynode", 0.3, 1.0),
            gamma=trial.suggest_float("gamma", 1e-6, 5.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        )
    if model_name == "RF":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 50, 600),
            max_depth=trial.suggest_int("max_depth", 3, 25),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
            class_weight=trial.suggest_categorical("class_weight", ["none", "balanced"]),
        )
    raise ValueError(f"Unknown model: {model_name}")


def _make_factory(model_name, params, random_state, xgb_device, n_jobs=-1):
    if model_name == "LR":
        return lr_factory(params, random_state, n_jobs)
    if model_name == "XGBoost":
        return xgb_factory(params, random_state, xgb_device, n_jobs)
    if model_name == "RF":
        return rf_factory(params, random_state, n_jobs)
    raise ValueError(f"Unknown model: {model_name}")


def _nested_tune_predict(
    model_name: str,
    stage: str,
    X_std: np.ndarray,
    X_raw: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    eligible: np.ndarray,
    outer_train_idx: np.ndarray,
    outer_heldout_idx: np.ndarray,
    args,
    seed: int,
):
    """D5 nested Optuna 50-trial search on outer_train, per-fold threshold from inner CV.

    Uses X_std for LR, X_raw for tree models. Every model tunes on inner log loss;
    inner AUPRC is recorded for reference only.
    """
    X_features = X_std if model_name == "LR" else X_raw
    fit_idx = outer_train_idx[eligible[outer_train_idx]]
    if len(np.unique(y[fit_idx])) < 2:
        raise ValueError(f"{stage}/{model_name} outer_train has fewer than two classes")

    splitter = StratifiedGroupKFold(
        n_splits=args.n_inner_folds, shuffle=True, random_state=seed,
    )
    inner_splits = list(splitter.split(
        np.zeros(len(fit_idx)), y[fit_idx], groups[fit_idx],
    ))

    def objective(trial):
        params = _suggest_params(trial, model_name, stage)
        factory = _make_factory(
            model_name, params, args.random_state, args.xgb_device, args.n_jobs,
        )
        scores = []
        losses = []
        inner_targets = []
        inner_probs = []
        for tr_local, va_local in inner_splits:
            tr = fit_idx[tr_local]
            va = fit_idx[va_local]
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            model = factory().fit(X_features[tr], y[tr])
            prob = model.predict_proba(X_features[va])[:, 1]
            score = average_precision_score(y[va], prob)
            if np.isfinite(score):
                scores.append(score)
                losses.append(log_loss(y[va], prob, labels=[0, 1]))
            inner_targets.extend(y[va].tolist())
            inner_probs.extend(prob.tolist())
        if not scores:
            raise optuna.TrialPruned("No inner fold had both classes")
        trial.set_user_attr("inner_val_target", inner_targets)
        trial.set_user_attr("inner_val_prob", inner_probs)
        trial.set_user_attr("inner_auprc", float(np.mean(scores)))
        return -float(np.mean(losses))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    inner_val_target = np.array(
        study.best_trial.user_attrs.get("inner_val_target", []), dtype=int,
    )
    inner_val_prob = np.array(
        study.best_trial.user_attrs.get("inner_val_prob", []), dtype=float,
    )
    threshold = best_f1_threshold(inner_val_target, inner_val_prob)

    factory = _make_factory(
        model_name, study.best_params, args.random_state, args.xgb_device, args.n_jobs,
    )
    final_model = factory().fit(X_features[fit_idx], y[fit_idx])
    heldout_prob = final_model.predict_proba(X_features[outer_heldout_idx])[:, 1]
    return {
        "params": dict(study.best_params),
        "objective": "neg_log_loss",
        "tune_score": float(study.best_value),
        "inner_cv_score": study.best_trial.user_attrs["inner_auprc"],
        "threshold": threshold,
        "heldout_probability": heldout_prob,
    }


def _cascade_row(name, y_true, prob, groups, args):
    threshold = best_f1_threshold(y_true, prob)
    pooled = evaluate(y_true, prob, threshold)
    au = bootstrap_ci(y_true, prob, groups, roc_auc_score, args.bootstrap_n, args.random_state)
    ap = bootstrap_ci(y_true, prob, groups, average_precision_score, args.bootstrap_n, args.random_state)
    return {
        "Task": name,
        "N": len(y_true),
        "Pos": int(y_true.sum()),
        "Threshold": threshold,
        "Pooled AUROC": round(pooled["AUROC"], 3),
        "AUROC 95%CI": f"[{au[1]:.3f}, {au[2]:.3f}]",
        "Pooled AUPRC": round(pooled["AUPRC"], 3),
        "AUPRC 95%CI": f"[{ap[1]:.3f}, {ap[2]:.3f}]",
        "F1": round(pooled["F1"], 3),
        "Prec": round(pooled["Prec"], 3),
        "Rec": round(pooled["Rec"], 3),
    }


def main():
    args = parse_args()
    feature_dir = Path(args.feature_dir).expanduser().resolve()
    gt_path = Path(args.gt_path).expanduser().resolve()
    results_dir = Path(args.results_dir).expanduser().resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    df, feat_cols = load_hierarchical_cohort(feature_dir, gt_path)
    y1 = df["Y1"].values
    y2 = df["Y2"].values
    y3 = df["Y3"].values
    y2_int = np.nan_to_num(y2, nan=0).astype(int)
    y3_int = np.nan_to_num(y3, nan=0).astype(int)
    groups = df["PATID"].values
    X_raw = df[feat_cols].values.astype(float)
    X_std = StandardScaler().fit_transform(X_raw)

    folds_source = PROJECT_ROOT
    fold_id = align_outer_folds(df["PATENCCSNID"], project_root=folds_source)
    if set(fold_id) != set(range(args.n_folds)):
        raise ValueError(
            f"data/folds.csv does not populate every outer fold: {sorted(set(fold_id))}"
        )
    folds = [
        (np.where(fold_id != k)[0], np.where(fold_id == k)[0])
        for k in range(args.n_folds)
    ]

    g3_per_fold = pd.Series(fold_id[df["group_id"] == 3]).value_counts().sort_index()
    if not (g3_per_fold >= 1).all():
        raise ValueError(f"A fold has 0 G3 cases: {g3_per_fold.to_dict()}")

    mask_y1 = (y1 == 1)
    mask_y2 = (df["Y2"] == 1).values

    print(
        f"Cohort: {len(df)} encounters  |  {df.PATID.nunique()} patients  |  "
        f"{len(feat_cols)} features"
    )
    print("Joint groups:", df["group"].value_counts().reindex(GROUP_ORDER).to_dict())
    print("G3 per fold: ", g3_per_fold.to_dict())
    print(f"Y1=1 pool: {int(mask_y1.sum())} | Y2=1 pool: {int(mask_y2.sum())}")

    rows = []
    for k, (_, va) in enumerate(folds):
        counts = df.iloc[va]["group"].value_counts().reindex(GROUP_ORDER).fillna(0).astype(int)
        rows.append({
            "Fold": k, "N_val": len(va), **counts.to_dict(),
            "N_val_pts": int(pd.Series(groups[va]).nunique()),
        })
    rows.append({
        "Fold": "Total", "N_val": len(df),
        **df["group"].value_counts().reindex(GROUP_ORDER).astype(int).to_dict(),
        "N_val_pts": int(df.PATID.nunique()),
    })
    pd.DataFrame(rows).to_csv(results_dir / "table1_cohort_folds.csv", index=False)

    if args.dry_run:
        print("Dry run complete: cohort, folds, and label masks validated.")
        return

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    stage_models = {
        "S1": ("LR", "XGBoost", "RF"),
        "S2": ("LR", "XGBoost"),
        "S3": ("LR", "XGBoost"),
    }
    stage_targets = {"S1": y1, "S2": y2_int, "S3": y3_int}
    stage_eligible = {
        "S1": np.ones(len(df), dtype=bool),
        "S2": mask_y1,
        "S3": mask_y2,
    }

    # Nested D5: 5 outer × 3 inner × Optuna 50 × log-loss objective.
    oof_probs: dict[str, dict[str, np.ndarray]] = {}
    fold_thresholds: dict[str, dict[str, list[float]]] = {}
    inner_scores: dict[tuple[str, str, int], float] = {}
    hyperparam_rows = []
    for stage in ("S1", "S2", "S3"):
        y_stage = stage_targets[stage]
        eligible = stage_eligible[stage]
        oof_probs[stage] = {}
        fold_thresholds[stage] = {}
        for model_name in stage_models[stage]:
            heldout_prob_full = np.full(len(df), np.nan)
            fold_thresholds[stage][model_name] = [np.nan] * args.n_folds
            for outer_fold in range(args.n_folds):
                outer_train_idx = np.where(fold_id != outer_fold)[0]
                outer_heldout_idx = np.where(fold_id == outer_fold)[0]
                result = _nested_tune_predict(
                    model_name=model_name,
                    stage=stage,
                    X_std=X_std,
                    X_raw=X_raw,
                    y=y_stage,
                    groups=groups,
                    eligible=eligible,
                    outer_train_idx=outer_train_idx,
                    outer_heldout_idx=outer_heldout_idx,
                    args=args,
                    seed=args.random_state + outer_fold,
                )
                heldout_prob_full[outer_heldout_idx] = result["heldout_probability"]
                fold_thresholds[stage][model_name][outer_fold] = result["threshold"]
                inner_scores[(stage, model_name, outer_fold)] = result["tune_score"]
                hyperparam_rows.append({
                    "stage": stage,
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "objective": result["objective"],
                    "tune_score": result["tune_score"],
                    "inner_cv_score": result["inner_cv_score"],
                    "threshold": result["threshold"],
                    "params_json": json.dumps(result["params"], sort_keys=True),
                })
                print(
                    f"{stage} {model_name:8s} fold {outer_fold}: "
                    f"inner_logloss={-result['tune_score']:.3f} "
                    f"inner_AUPRC={result['inner_cv_score']:.3f} thr={result['threshold']:.2f}"
                )
            oof_probs[stage][model_name] = heldout_prob_full

    # Per-fold selected model per stage: highest inner-CV neg log loss.
    fold_selected: list[dict] = []
    stage_selected_model_per_fold: dict[str, list[str]] = {stage: [] for stage in stage_models}
    for stage in stage_models:
        for outer_fold in range(args.n_folds):
            scores = {
                m: inner_scores[(stage, m, outer_fold)] for m in stage_models[stage]
            }
            best = max(scores, key=scores.get)
            stage_selected_model_per_fold[stage].append(best)
            fold_selected.append({
                "stage": stage,
                "outer_fold": outer_fold,
                "selected_model": best,
                "inner_neg_log_loss": scores[best],
                "threshold": fold_thresholds[stage][best][outer_fold],
                "inner_scores_json": json.dumps(scores, sort_keys=True),
            })

    # Conditional metrics per (stage, model): pooled OOF probs, per-fold thresholds.
    def _pooled_metrics(stage: str, model_name: str):
        eligible = stage_eligible[stage]
        prob = oof_probs[stage][model_name]
        y_stage = stage_targets[stage]
        ok = eligible & ~np.isnan(prob)
        y_ok = y_stage[ok]
        prob_ok = prob[ok]
        groups_ok = groups[ok]
        fold_ok = fold_id[ok]
        # Per-row threshold from that row's outer fold.
        thr_row = np.array([
            fold_thresholds[stage][model_name][int(f)] for f in fold_ok
        ])
        pred_ok = (prob_ok >= thr_row).astype(int)
        auroc = roc_auc_score(y_ok, prob_ok) if len(np.unique(y_ok)) > 1 else np.nan
        auprc = average_precision_score(y_ok, prob_ok)
        au = bootstrap_ci(
            y_ok, prob_ok, groups_ok, roc_auc_score,
            args.bootstrap_n, args.random_state,
        )
        ap = bootstrap_ci(
            y_ok, prob_ok, groups_ok, average_precision_score,
            args.bootstrap_n, args.random_state,
        )
        return {
            "Stage": stage,
            "Model": model_name,
            "N": int(ok.sum()),
            "Pos": int(y_ok.sum()),
            "Threshold (mean)": float(np.mean(fold_thresholds[stage][model_name])),
            "Fold thresholds": json.dumps(
                [round(float(t), 2) for t in fold_thresholds[stage][model_name]]
            ),
            "Pooled AUROC": round(float(auroc), 3) if np.isfinite(auroc) else np.nan,
            "AUROC 95%CI": f"[{au[1]:.3f}, {au[2]:.3f}]",
            "Pooled AUPRC": round(float(auprc), 3),
            "AUPRC 95%CI": f"[{ap[1]:.3f}, {ap[2]:.3f}]",
            "Pooled F1": round(
                f1_score(y_ok, pred_ok, zero_division=0), 3,
            ),
            "Prec": round(precision_score(y_ok, pred_ok, zero_division=0), 3),
            "Rec": round(recall_score(y_ok, pred_ok, zero_division=0), 3),
        }

    conditional_rows = []
    per_fold_rows = []
    for stage in stage_models:
        eligible = stage_eligible[stage]
        y_stage = stage_targets[stage]
        for model_name in stage_models[stage]:
            conditional_rows.append(_pooled_metrics(stage, model_name))
            prob = oof_probs[stage][model_name]
            for outer_fold in range(args.n_folds):
                fold_mask = (fold_id == outer_fold) & eligible & ~np.isnan(prob)
                yf = y_stage[fold_mask]
                pf = prob[fold_mask]
                thr = fold_thresholds[stage][model_name][outer_fold]
                per_fold_rows.append({
                    "Stage": stage,
                    "Model": model_name,
                    "outer_fold": outer_fold,
                    "N": int(fold_mask.sum()),
                    "Pos": int(yf.sum()),
                    "threshold": thr,
                    "AUROC": (
                        float(roc_auc_score(yf, pf))
                        if len(yf) > 0 and len(np.unique(yf)) > 1 else np.nan
                    ),
                    "AUPRC": (
                        float(average_precision_score(yf, pf))
                        if len(yf) > 0 and yf.sum() > 0 else np.nan
                    ),
                    "F1": float(f1_score(yf, (pf >= thr).astype(int), zero_division=0)),
                })
    table2 = pd.DataFrame(conditional_rows)
    table2.to_csv(results_dir / "table2_conditional_metrics.csv", index=False)
    pd.DataFrame(per_fold_rows).to_csv(
        results_dir / "table2b_per_fold_metrics.csv", index=False,
    )

    # Cascade with per-fold selected models. Cascade thresholds intentionally
    # not derived (per D5; see note in src/multimodal_experiment.py).
    p1_selected = np.full(len(df), np.nan)
    p2_selected = np.full(len(df), np.nan)
    p3_selected = np.full(len(df), np.nan)
    tau_selected = {"S1": [np.nan] * args.n_folds, "S2": [np.nan] * args.n_folds, "S3": [np.nan] * args.n_folds}
    for outer_fold in range(args.n_folds):
        fold_mask = fold_id == outer_fold
        for stage, target_arr in (("S1", p1_selected), ("S2", p2_selected), ("S3", p3_selected)):
            m = stage_selected_model_per_fold[stage][outer_fold]
            target_arr[fold_mask] = oof_probs[stage][m][fold_mask]
            tau_selected[stage][outer_fold] = fold_thresholds[stage][m][outer_fold]

    p2_filled = np.nan_to_num(p2_selected, nan=0.0)
    p3_filled = np.nan_to_num(p3_selected, nan=0.0)
    cascade_overdose = p1_selected * p2_filled
    cascade_intentional = p1_selected * p2_filled * p3_filled
    y_overdose = ((df.Y1 == 1) & (df.Y2 == 1)).astype(int).values
    y_intentional = ((df.Y1 == 1) & (df.Y2 == 1) & (df.Y3 == 1)).astype(int).values

    def _cascade_metric(name, y_true, prob):
        au = bootstrap_ci(y_true, prob, groups, roc_auc_score, args.bootstrap_n, args.random_state)
        ap = bootstrap_ci(y_true, prob, groups, average_precision_score, args.bootstrap_n, args.random_state)
        return {
            "Task": name,
            "N": int(len(y_true)),
            "Pos": int(y_true.sum()),
            "Pooled AUROC": round(float(roc_auc_score(y_true, prob)), 3),
            "AUROC 95%CI": f"[{au[1]:.3f}, {au[2]:.3f}]",
            "Pooled AUPRC": round(float(average_precision_score(y_true, prob)), 3),
            "AUPRC 95%CI": f"[{ap[1]:.3f}, {ap[2]:.3f}]",
        }

    cascade_metrics_rows = [
        _cascade_metric("S1_related (Y1)", y1, p1_selected),
        _cascade_metric("Cascade overdose (Y1·Y2)", y_overdose, cascade_overdose),
        _cascade_metric("Cascade intentional (Y1·Y2·Y3)", y_intentional, cascade_intentional),
    ]
    pd.DataFrame(cascade_metrics_rows).to_csv(
        results_dir / "table3_cascade_metrics.csv", index=False,
    )

    # Funnel & hierarchical confusion matrix use per-fold selected-model thresholds.
    tau1_row = np.array([tau_selected["S1"][int(f)] for f in fold_id])
    tau2_row = np.array([tau_selected["S2"][int(f)] for f in fold_id])
    tau3_row = np.array([tau_selected["S3"][int(f)] for f in fold_id])
    pred_y1 = (p1_selected >= tau1_row).astype(int)
    pred_y2 = (p2_filled >= tau2_row).astype(int) & pred_y1
    pred_y3 = (p3_filled >= tau3_row).astype(int) & pred_y2

    def _gate(name, y_true, y_pred, n_enter):
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        flagged = tp + fp
        return {
            "Stage": name, "N_enter": n_enter, "N_flagged": flagged,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": round(tp / max(flagged, 1), 3),
            "Recall": round(tp / max(tp + fn, 1), 3),
            "F1": round((2 * tp) / max(2 * tp + fp + fn, 1), 3),
        }

    funnel = pd.DataFrame([
        _gate("S1 related", y1, pred_y1, n_enter=len(df)),
        _gate("S2 overdose", y_overdose, pred_y2, n_enter=int(pred_y1.sum())),
        _gate("S3 intentional", y_intentional, pred_y3, n_enter=int(pred_y2.sum())),
    ])
    funnel.to_csv(results_dir / "table4_hierarchy_funnel.csv", index=False)

    pred_group = np.zeros(len(df), dtype=int)
    pred_group[(pred_y1 == 1) & (pred_y2 == 0)] = 1
    pred_group[(pred_y1 == 1) & (pred_y2 == 1) & (pred_y3 == 0)] = 2
    pred_group[(pred_y1 == 1) & (pred_y2 == 1) & (pred_y3 == 1)] = 3
    true_group = df["group_id"].values
    cm = confusion_matrix(true_group, pred_group, labels=[0, 1, 2, 3])
    pd.DataFrame(
        cm,
        index=[f"true {g}" for g in GROUP_SHORT],
        columns=[f"pred {g}" for g in GROUP_SHORT],
    ).to_csv(results_dir / "table5_hierarchical_confusion_matrix.csv")

    oof_frame = pd.DataFrame({
        "PATID": groups,
        "PATENCCSNID": df["PATENCCSNID"].values,
        "outer_fold": fold_id,
        "true_group_id": true_group,
        "Y1": y1,
        "Y2": y2,
        "Y3": y3,
        "selected_S1_model": [stage_selected_model_per_fold["S1"][int(f)] for f in fold_id],
        "selected_S2_model": [stage_selected_model_per_fold["S2"][int(f)] for f in fold_id],
        "selected_S3_model": [stage_selected_model_per_fold["S3"][int(f)] for f in fold_id],
        "selected_S1_prob": p1_selected,
        "selected_S2_prob": p2_selected,
        "selected_S3_prob": p3_selected,
    })
    for stage in stage_models:
        for name, prob in oof_probs[stage].items():
            oof_frame[f"{stage.lower()}_prob_{name}"] = prob
    oof_frame.to_parquet(results_dir / "oof_predictions.parquet", index=False)

    pd.DataFrame(hyperparam_rows).to_csv(
        results_dir / "best_hyperparams.csv", index=False,
    )
    pd.DataFrame(fold_selected).to_csv(
        results_dir / "fold_selected_models.csv", index=False,
    )

    summary = {
        "cohort_encounters": int(len(df)),
        "cohort_patients": int(df.PATID.nunique()),
        "n_features": len(feat_cols),
        "n_folds": args.n_folds,
        "folds_source": "data/folds.csv",
        "folds_sha256": FROZEN_FOLDS_SHA256,
        "bootstrap_n": args.bootstrap_n,
        "n_trials": args.n_trials,
        "xgb_device": args.xgb_device,
        "n_jobs": args.n_jobs,
        "d5_protocol": {
            "n_inner_folds": args.n_inner_folds,
            "inner_seed_rule": "random_state + outer_fold",
            "n_trials": args.n_trials,
            "stage_objective": {"LR": "neg_log_loss", "RF": "neg_log_loss", "XGBoost": "neg_log_loss"},
            "threshold_source": "per_fold_inner_cv",
            "model_selection": "inner_cv_per_outer_fold",
            "model_selection_metric": "inner_cv_neg_log_loss",
        },
        "selected_model_by_fold": {
            stage: stage_selected_model_per_fold[stage] for stage in stage_models
        },
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Artefacts written to {results_dir}")


if __name__ == "__main__":
    main()
