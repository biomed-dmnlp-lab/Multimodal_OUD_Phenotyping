"""Assemble the curated deliverables from the raw pipeline outputs in intermediate/.

final/        official, citable outputs (only final models, only pre-specified comparisons)
diagnostics/  non-final outputs: leakage check, audit, seed stability, Optuna trials, inner OOF,
              extra comparisons. Not for the main results.
Re-running this script fully regenerates both folders.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from common import DIAG_DIR, FINAL_DIR, METRICS, PROB_COLS, RESULTS_DIR, load_cohort, metric_values

EVAL = RESULTS_DIR / "04_evaluation"

FINAL_MODELS = [
    "Structured LR (01)", "Structured XGB (01)", "Structured RF (01)", "Structured LR (05 M0)",
    "Structured XGB (05 M0)", "Notes XGB (03)", "M3 Projected (05)", "M4 Adaptive gated (05)",
    "L0 Fixed 50/50", "L0-LR Fixed 50/50 (sens.)", "L1 Learned weight", "L2 Logit stacking",
    "M4-LL (control)", "N1 Residual gated", "N2 Cross-attention",
]
ROLE = {
    "Structured LR (01)": "baseline (structured)", "Structured XGB (01)": "baseline (structured); late-fusion input",
    "Structured RF (01)": "baseline (structured)", "Structured LR (05 M0)": "baseline (structured); strongest structured-only",
    "Structured XGB (05 M0)": "baseline (structured)", "Notes XGB (03)": "baseline (notes); late-fusion input",
    "M3 Projected (05)": "reference neural fusion", "M4 Adaptive gated (05)": "reference neural fusion",
    "L0 Fixed 50/50": "new: late fusion", "L0-LR Fixed 50/50 (sens.)": "new: late fusion (sensitivity)",
    "L1 Learned weight": "new: late fusion", "L2 Logit stacking": "new: late fusion",
    "M4-LL (control)": "new: control (M4 under log-loss protocol)", "N1 Residual gated": "new: neural fusion",
    "N2 Cross-attention": "new: neural fusion",
}
PRIMARY_REFS = ["L0", "M4", "BestStructured"]
SHOW = ["AUROC_4c", "AUPRC_4c", "BalAcc", "MacroF1", "LogLoss", "AUROC_3p", "AUPRC_3p"]


def fmt(est, lo, hi, d=3):
    return f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def to_md(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def reset(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def main():
    tables, figures, preds = (reset(FINAL_DIR) / "tables"), FINAL_DIR / "figures", FINAL_DIR / "predictions"
    for p in (tables, figures, preds):
        p.mkdir(parents=True, exist_ok=True)
    reset(DIAG_DIR)
    summary = json.loads((EVAL / "evaluation_summary.json").read_text())

    # T1 performance table
    perf = pd.read_csv(EVAL / "table_performance_comparison.csv").set_index("model").loc[FINAL_MODELS].reset_index()
    perf.insert(1, "role", perf["model"].map(ROLE))
    perf.drop(columns=["family"]).to_csv(tables / "T1_performance_comparison.csv", index=False)
    t1 = perf[["model", "role"]].copy()
    for m in SHOW:
        t1[m] = [fmt(r[m], r[f"{m}_lo"], r[f"{m}_hi"]) for _, r in perf.iterrows()]
    (tables / "T1_performance_comparison.md").write_text(
        "Pooled outer-test metrics, 721 encounters; [patient-cluster bootstrap 95% CI, 2,000 replicates]. "
        "3p = macro over the three non-intentional phenotypes (four-class predictions, all encounters).\n\n" + to_md(t1))

    # T2 paired differences (pre-specified references only)
    paired = pd.read_csv(EVAL / "paired_bootstrap_differences.csv")
    new = [m for m in FINAL_MODELS if ROLE[m].startswith("new")]
    t2 = paired[paired.model.isin(new) & paired.reference_role.isin(PRIMARY_REFS) & paired.metric.isin(SHOW)]
    t2.to_csv(tables / "T2_paired_differences_vs_L0_M4_best_structured.csv", index=False)
    wide = t2.assign(v=[fmt(r["diff"], r.ci_lo, r.ci_hi) for _, r in t2.iterrows()]).pivot_table(
        index=["reference_role", "reference", "model"], columns="metric", values="v", aggfunc="first")[SHOW].reset_index()
    (tables / "T2_paired_differences_vs_L0_M4_best_structured.md").write_text(
        "Paired difference (model minus reference) with patient-cluster bootstrap 95% CI (same 2,000 resamples for all models). "
        f"Best structured = {summary['strongest_structured_only_baseline']} (highest pooled four-class AUROC among structured-only models). "
        "For LogLoss, negative is better.\n\n" + to_md(wide))

    # T3 per-fold
    fold = pd.read_csv(EVAL / "per_fold_metrics.csv")
    fold[fold.model.isin(FINAL_MODELS)].to_csv(tables / "T3_per_fold_metrics.csv", index=False)
    fdiff = pd.read_csv(EVAL / "per_fold_paired_differences.csv")
    fdiff[fdiff.model.isin(new) & fdiff.reference_role.isin(PRIMARY_REFS)].to_csv(tables / "T3b_per_fold_paired_differences.csv", index=False)

    # T4 subgroup, T5 ICD-negative
    sub = pd.read_csv(EVAL / "subgroup_ED_vs_inpatient.csv")
    sub[sub.model.isin(FINAL_MODELS) & sub.care_setting.isin(["ED", "Inpatient"])].to_csv(tables / "T4_subgroup_ED_vs_inpatient.csv", index=False)
    icd = pd.read_csv(EVAL / "icd_negative_recovery_and_false_positives.csv")
    icd.set_index("model").loc[FINAL_MODELS].reset_index().to_csv(tables / "T5_icd_negative_recovery_and_false_positives.csv", index=False)

    # T6 late-fusion parameters (clean nested only), T7 neural details, T8 cost
    weights = pd.read_csv(RESULTS_DIR / "05_model_details" / "late_fusion_learned_weights_by_fold.csv")
    weights[weights.text_source == "clean"].drop(columns=["text_source"]).to_csv(tables / "T6_late_fusion_learned_parameters_by_fold.csv", index=False)
    shutil.copy(RESULTS_DIR / "05_model_details" / "neural_fold_details.csv", tables / "T7_neural_training_details_by_fold.csv")
    shutil.copy(RESULTS_DIR / "05_model_details" / "neural_summary.csv", tables / "T7b_neural_training_summary.csv")
    shutil.copy(RESULTS_DIR / "05_model_details" / "nested_text_crossfit_cost.csv", tables / "T8_nested_text_crossfit_cost.csv")

    # Figure
    for ext in ("png", "pdf", "svg"):
        shutil.copy(EVAL / f"fig_fusion_benchmark.{ext}", figures / f"Fig1_fusion_benchmark.{ext}")

    # Final OOF predictions (one long file, seed-0 neural predictions)
    cohort, _, _ = load_cohort()
    ids = cohort["PATENCCSNID"].to_numpy()
    import importlib
    ev = importlib.import_module("04_evaluate")
    probs, _ = ev.load_all(ids)
    rows = []
    for m in FINAL_MODELS:
        f = cohort[["PATID", "PATENCCSNID", "outer_fold", "care_setting", "icd_opioid_positive"]].copy()
        f.insert(0, "model", m)
        f["true_class_id"] = cohort["class_id"].to_numpy()
        f["predicted_class_id"] = probs[m].argmax(1)
        f[PROB_COLS] = probs[m]
        rows.append(f)
    pd.concat(rows).to_csv(preds / "final_oof_predictions.csv", index=False)

    # ---------------- diagnostics
    # Raw diagnostic inputs (naive late-fusion OOF/weights, 00_audit, Optuna trials, clean inner OOF) are not
    # copied here; they live once in intermediate/02_late_fusion, 00_audit and 03_neural_fusion.
    d1 = DIAG_DIR / "D1_leakage_naive_late_fusion"
    d1.mkdir()
    full = pd.read_csv(EVAL / "table_performance_comparison.csv").set_index("model")
    full.loc[["L1 Learned weight", "L1-naive (leaky diag.)", "L2 Logit stacking", "L2-naive (leaky diag.)"], SHOW].to_csv(d1 / "clean_vs_naive_metrics.csv")
    d3 = DIAG_DIR / "D3_neural_seed_stability"
    d3.mkdir()
    y = cohort["class_id"].to_numpy()
    stab = []
    for arch in ("M4-LL", "N1", "N2"):
        oof = pd.read_csv(RESULTS_DIR / "03_neural_fusion" / f"oof_predictions_{arch}.csv", dtype={"PATENCCSNID": str})
        oof.to_csv(d3 / f"oof_predictions_{arch}_all_seeds.csv", index=False)
        for model, frame in oof.groupby("model"):
            p = frame.set_index("PATENCCSNID").loc[ids, PROB_COLS].to_numpy()
            stab.append({"arch": arch, "run": model, **metric_values(y, p)})
    stab = pd.DataFrame(stab)
    stab.to_csv(d3 / "pooled_metrics_by_seed.csv", index=False)
    stab.groupby("arch")[METRICS].agg(["mean", "std", "min", "max"]).to_csv(d3 / "pooled_metrics_seed_summary.csv")
    d6 = DIAG_DIR / "D6_extra_comparisons"
    d6.mkdir()
    paired[~(paired.model.isin(new) & paired.reference_role.isin(PRIMARY_REFS))].to_csv(d6 / "paired_differences_other.csv", index=False)
    pd.read_csv(EVAL / "subgroup_ED_vs_inpatient.csv").query("care_setting == 'Outpatient'").to_csv(d6 / "subgroup_outpatient_n11.csv", index=False)
    print(t1[["model"] + SHOW[:2] + ["LogLoss"]].to_string(index=False))
    print("final files:", sum(1 for p in FINAL_DIR.rglob("*") if p.is_file()), "| diagnostics files:", sum(1 for p in DIAG_DIR.rglob("*") if p.is_file()))
    print("seed stability:\n", stab.groupby("arch")[["AUROC_4c", "AUPRC_4c", "LogLoss"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
