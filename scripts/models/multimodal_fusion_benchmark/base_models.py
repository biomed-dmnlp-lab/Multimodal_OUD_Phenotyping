"""Exact re-implementations of the 01 structured XGBoost and 03 notes XGBoost fits."""
from __future__ import annotations

import json

import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight

from common import N_CLASSES, OLD_RESULTS


def load_params(which):
    if which == "structured_xgb":
        frame = pd.read_csv(OLD_RESULTS / "01_structured_features_multiclass_baseline/best_hyperparams.csv")
        frame = frame[frame["model"] == "XGBoost"]
    elif which == "notes_xgb":
        frame = pd.read_csv(OLD_RESULTS / "03_multiclass_prediction_clinicalbert/best_hyperparams.csv")
        frame = frame[(frame["strategy"] == "full_attention") & (frame["model"] == "XGBoost")]
    else:
        raise ValueError(which)
    return {int(r.outer_fold): json.loads(r.params_json) for r in frame.itertuples()}


def _xgb(params, seed, device, n_jobs):
    return xgb.XGBClassifier(
        **{k: v for k, v in params.items() if k != "balanced_weights"},
        objective="multi:softprob", num_class=N_CLASSES, eval_metric="mlogloss",
        tree_method="hist", device=device, random_state=seed, n_jobs=n_jobs, verbosity=0,
    )


def fit_structured(params, features, target, seed):
    """01_train_multiclass_structured_baseline.build_model('XGBoost') + fit_model."""
    model = make_pipeline(SimpleImputer(strategy="median"), _xgb(params, seed, "cpu", 1))
    kwargs = {}
    if params.get("balanced_weights", False):
        kwargs["xgbclassifier__sample_weight"] = compute_sample_weight("balanced", target)
    return model.fit(features, target, **kwargs)


def fit_text(params, features, target, seed):
    """08_evaluate_multiclass_embeddings.build_model('XGBoost') + fit_model (cuda, raw embeddings)."""
    model = _xgb(params, seed, "cuda", 1)
    kwargs = {}
    if params.get("balanced_weights", False):
        kwargs["sample_weight"] = compute_sample_weight("balanced", target)
    return model.fit(features, target, **kwargs)
