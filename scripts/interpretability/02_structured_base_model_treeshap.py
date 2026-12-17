"""Exact TreeSHAP for the L2 structured base model (Structured XGBoost, 01).

Each outer fold's model is refit from the stored fold-k hyperparameters with the same seed
used by the 09 audit (42 + k), which reproduces the stored outer-test OOF probabilities.
SHAP values are computed for that fold's held-out encounters only, on the XGBoost raw
margin (per-class softmax logit) scale, using xgboost's native TreeSHAP (pred_contribs).
These explain the structured BASE model, not the final L2 output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCH_CODE = PROJECT_ROOT / "scripts" / "models" / "multimodal_fusion_benchmark"
BENCH = PROJECT_ROOT / "results" / "09_multimodal_fusion_benchmark"
OUT = PROJECT_ROOT / "results" / "12_multiclass_l2_stacking_interpretability" / "base_model_structured_shap"
sys.path.insert(0, str(BENCH_CODE))

from base_models import fit_structured, load_params  # noqa: E402
from common import MULTICLASS_ORDER, OLD_RESULTS, PROB_COLS, load_cohort  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, structured, feature_columns = load_cohort()
    ids, y, folds = cohort["PATENCCSNID"].to_numpy(), cohort["class_id"].to_numpy(), cohort["outer_fold"].to_numpy()
    stored = pd.read_csv(OLD_RESULTS / "01_structured_features_multiclass_baseline/oof_predictions.csv",
                         dtype={"PATID": str, "PATENCCSNID": str})
    stored = stored[stored["model"] == "XGBoost"].set_index("PATENCCSNID").loc[ids, PROB_COLS].to_numpy(float)
    params = load_params("structured_xgb")
    K, F = len(MULTICLASS_ORDER), len(feature_columns)

    rows, checks = [], []
    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        pipe = fit_structured(params[k], structured[tr], y[tr], 42 + k)
        imputer, model = pipe.steps[0][1], pipe.steps[-1][1]
        x_te = imputer.transform(structured[te])
        prob = pipe.predict_proba(structured[te])
        dm = xgb.DMatrix(x_te)
        booster = model.get_booster()
        contrib = booster.predict(dm, pred_contribs=True)  # (n, K, F+1); last column = bias
        margin = booster.predict(dm, output_margin=True)
        assert contrib.shape == (len(te), K, F + 1)
        sm = np.exp(margin - margin.max(1, keepdims=True))
        sm /= sm.sum(1, keepdims=True)
        checks.append({
            "outer_fold": k, "n_heldout": len(te),
            "max_abs_prob_diff_vs_stored_oof": float(np.abs(prob - stored[te]).max()),
            "max_abs_additivity_error_margin": float(np.abs(contrib.sum(2) - margin).max()),
            "max_abs_softmax_margin_vs_predict_proba": float(np.abs(sm - prob).max()),
            "hyperparameters": params[k],
        })
        for c in range(K):
            frame = pd.DataFrame({
                "PATENCCSNID": np.repeat(ids[te], F), "outer_fold": k,
                "true_class": np.repeat(np.array(MULTICLASS_ORDER)[y[te]], F),
                "target_class_id": c, "target_class": MULTICLASS_ORDER[c],
                "feature": np.tile(feature_columns, len(te)),
                "feature_value_raw": structured[te].reshape(-1),
                "feature_value_imputed": x_te.reshape(-1),
                "shap_margin": contrib[:, c, :F].reshape(-1),
                "base_value_margin": np.repeat(contrib[:, c, F], F),
            })
            rows.append(frame)
    shap_long = pd.concat(rows, ignore_index=True)
    shap_long.to_csv(OUT / "structured_xgb01_treeshap_oof.csv.gz", index=False)

    shap_long["abs_shap"] = shap_long["shap_margin"].abs()
    by_class = (shap_long.groupby(["target_class_id", "target_class", "feature"])
                .agg(mean_abs_shap_margin=("abs_shap", "mean"), mean_shap_margin=("shap_margin", "mean"))
                .reset_index())
    by_class["rank_within_class"] = by_class.groupby("target_class_id")["mean_abs_shap_margin"].rank(ascending=False, method="first").astype(int)
    by_class.sort_values(["target_class_id", "rank_within_class"]).to_csv(
        OUT / "structured_xgb01_treeshap_importance_by_class.csv", index=False)
    overall = (by_class.groupby("feature")["mean_abs_shap_margin"].mean().rename("mean_abs_shap_margin_avg_over_classes")
               .sort_values(ascending=False).reset_index())
    overall["rank"] = np.arange(1, len(overall) + 1)
    overall.to_csv(OUT / "structured_xgb01_treeshap_importance_global.csv", index=False)
    (OUT / "structured_xgb01_treeshap_checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps([{k: v for k, v in c.items() if k != "hyperparameters"} for c in checks], indent=1))
    print(overall.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
