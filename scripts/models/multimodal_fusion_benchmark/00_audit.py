"""Audit of the 01/03/05/06 artifacts used by the fusion benchmark.

Checks: run versions/timestamps, fold IDs vs data/folds.csv, recomputed metrics vs stored
tables, exact refit reproducibility of the base XGBoost models from stored params, and the
inner-CV vs outer-test gap of the task-adapted text model (label leakage into embeddings).
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from common import (
    OLD_RESULTS, PROB_COLS, PROJECT_ROOT, RESULTS_DIR, TEXT_OUTER_ROOT, load_cohort,
    metric_values, outer_splits, outer_text_embeddings, write_json,
)
from base_models import fit_structured, fit_text, load_params

OUT = RESULTS_DIR / "00_audit"


def mtime(path):
    return pd.Timestamp(os.path.getmtime(path), unit="s").isoformat()


def load_oof(name, **filters):
    frame = pd.read_csv(OLD_RESULTS / name, dtype={"PATID": str, "PATENCCSNID": str})
    for key, value in filters.items():
        frame = frame[frame[key] == value]
    return frame


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, structured, _ = load_cohort()
    ids = cohort["PATENCCSNID"].to_numpy()
    target = cohort["class_id"].to_numpy()
    fold_ids = cohort["outer_fold"].to_numpy()

    folds_sha = hashlib.sha256((PROJECT_ROOT / "data" / "folds.csv").read_bytes()).hexdigest()
    sources = {
        "01 Structured LR": ("01_structured_features_multiclass_baseline/oof_predictions.csv", {"model": "LR"}),
        "01 Structured XGB": ("01_structured_features_multiclass_baseline/oof_predictions.csv", {"model": "XGBoost"}),
        "01 Structured RF": ("01_structured_features_multiclass_baseline/oof_predictions.csv", {"model": "RF"}),
        "03 Notes XGB (full_attention)": ("03_multiclass_prediction_clinicalbert/oof_predictions.csv", {"strategy": "full_attention", "model": "XGBoost"}),
        "03 Notes LR (full_attention)": ("03_multiclass_prediction_clinicalbert/oof_predictions.csv", {"strategy": "full_attention", "model": "LR"}),
        "03 Notes XGB (mean_mean)": ("03_multiclass_prediction_clinicalbert/oof_predictions.csv", {"strategy": "mean_mean", "model": "XGBoost"}),
        "05 M0-LR": ("05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M0-LR"}),
        "05 M0-XGB": ("05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M0-XGB"}),
        "05 M1-LR": ("05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M1-LR"}),
        "05 M2-LR": ("05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M2-LR"}),
        "05 M3": ("05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M3"}),
        "05 M4": ("05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M4"}),
    }
    rows = []
    for label, (path, filters) in sources.items():
        frame = load_oof(path, **filters).set_index("PATENCCSNID").loc[ids]
        fold_col = "outer_fold" if "outer_fold" in frame else "fold"
        prob = frame[PROB_COLS].to_numpy(float)
        rows.append({
            "source": label,
            "file": path,
            "file_mtime": mtime(OLD_RESULTS / path),
            "n": len(frame),
            "fold_id_mismatch_vs_folds_csv": int((frame[fold_col].to_numpy() != fold_ids).sum()),
            "label_mismatch": int((frame["true_class_id"].to_numpy() != target).sum()),
            "prob_row_sum_max_dev": float(np.abs(prob.sum(1) - 1).max()),
            **metric_values(target, prob),
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / "oof_inventory_and_recomputed_metrics.csv", index=False)

    # Stored-table values for the same models (to show the reported numbers we reproduce).
    stored = []
    t01 = pd.read_csv(OLD_RESULTS / "01_structured_features_multiclass_baseline/table2_pooled_metrics.csv")
    for _, r in t01.iterrows():
        stored.append({"source": f"01 Structured {r['model']}", "stored_AUROC": r["Macro OVR AUROC"], "stored_AUPRC": r["Macro OVR AUPRC"], "stored_BalAcc": r["Balanced accuracy"], "stored_MacroF1": r["Macro F1"]})
    t03 = pd.read_csv(OLD_RESULTS / "03_multiclass_prediction_clinicalbert/table2_pooled_metrics.csv")
    for _, r in t03.iterrows():
        stored.append({"source": f"03 {r['Strategy']} {r['Model']}", "stored_AUROC": r["Macro OVR AUROC"], "stored_AUPRC": r["Macro OVR AUPRC"], "stored_BalAcc": r["Balanced accuracy"], "stored_MacroF1": r["Macro F1"], "stored_mean_innerCV_AUROC": r["Mean inner-CV Macro OVR AUROC"]})
    t05 = pd.read_csv(OLD_RESULTS / "05_multiclass_multimodal_fusion/pooled_metrics.csv")
    for _, r in t05.iterrows():
        stored.append({"source": f"05 {r['model']}", "stored_AUROC": r["Macro OVR AUROC"], "stored_AUPRC": r["Macro OVR AUPRC"], "stored_BalAcc": r["Balanced accuracy"], "stored_MacroF1": r["Macro F1"]})
    pd.DataFrame(stored).to_csv(OUT / "stored_table_values.csv", index=False)

    # Exact refit reproducibility of the two late-fusion inputs from stored hyperparameters.
    repro = []
    xgb_oof = load_oof("01_structured_features_multiclass_baseline/oof_predictions.csv", model="XGBoost").set_index("PATENCCSNID").loc[ids]
    txt_oof = load_oof("03_multiclass_prediction_clinicalbert/oof_predictions.csv", strategy="full_attention", model="XGBoost").set_index("PATENCCSNID").loc[ids]
    s_params, t_params = load_params("structured_xgb"), load_params("notes_xgb")
    for k, (tr, te) in enumerate(outer_splits(fold_ids)):
        ps = fit_structured(s_params[k], structured[tr], target[tr], 42 + k).predict_proba(structured[te])
        text = outer_text_embeddings(ids, k)
        pt = fit_text(t_params[k], text[tr], target[tr], 42 + k).predict_proba(text[te])
        repro.append({
            "outer_fold": k,
            "structured_xgb_max_abs_diff": float(np.abs(ps - xgb_oof[PROB_COLS].to_numpy()[te]).max()),
            "notes_xgb_max_abs_diff": float(np.abs(pt - txt_oof[PROB_COLS].to_numpy()[te]).max()),
        })
    pd.DataFrame(repro).to_csv(OUT / "base_model_refit_reproduction.csv", index=False)

    # Label exposure of the outer-fold text encoder on outer-training encounters.
    exposure = []
    for k in range(5):
        split = pd.read_csv(TEXT_OUTER_ROOT / f"fold_{k}" / "stage1" / "split_manifest.csv", dtype={"PATENCCSNID": str})
        hist = pd.read_csv(TEXT_OUTER_ROOT / f"fold_{k}" / "stage1" / "training_history.csv")
        exposure.append({
            "outer_fold": k,
            **{f"n_{s}": int((split["split"] == s).sum()) for s in ("train", "inner_validation", "heldout")},
            "stage1_selected_epoch": int(hist["test_roc_auc_macro_ovr"].idxmax() + 1) if hist["test_roc_auc_macro_ovr"].notna().any() else len(hist),
            "stage1_selection_auc_available": bool(hist["test_roc_auc_macro_ovr"].notna().any()),
            "stage1_epochs": len(hist),
        })
    pd.DataFrame(exposure).to_csv(OUT / "text_encoder_label_exposure.csv", index=False)

    write_json(OUT / "audit_summary.json", {
        "folds_csv_sha256": folds_sha,
        "folds_sha_matches_frozen": folds_sha == "d937dabac45964fe1fddeb67d730658fb56e61bde2afb11e49244f80d7a3ef30",
        "n_encounters": len(cohort), "n_patients": int(cohort["PATID"].nunique()),
        "class_counts": cohort["multiclass_label"].value_counts().to_dict(),
        "run_summaries": {
            name: json.loads((OLD_RESULTS / name).read_text()).get("d5_protocol")
            for name in [
                "01_structured_features_multiclass_baseline/run_summary.json",
                "03_multiclass_prediction_clinicalbert/modeling_run_summary.json",
                "05_multiclass_multimodal_fusion/run_summary.json",
                "06_multilabel_multimodal_fusion/run_summary.json",
            ]
        },
    })
    print(audit[["source", "file_mtime", "fold_id_mismatch_vs_folds_csv", "AUROC_4c", "AUPRC_4c", "BalAcc", "MacroF1", "LogLoss"]].to_string(index=False))
    print(pd.DataFrame(repro).to_string(index=False))
    print(pd.DataFrame(exposure).to_string(index=False))


if __name__ == "__main__":
    main()
