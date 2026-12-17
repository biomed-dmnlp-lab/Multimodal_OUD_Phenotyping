"""Evaluation of the fusion benchmark: pooled metrics, paired patient-cluster bootstrap,
per-fold results, figure, ED/Inpatient subgroups and ICD-negative encounter analysis.
Evaluation only -- nothing here feeds back into any model, weight or hyperparameter."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CONFIG, METRICS, OLD_RESULTS, PROB_COLS, RESULTS_DIR, load_cohort, metric_values  # noqa: E402

OUT = RESULTS_DIR / "04_evaluation"
B = CONFIG["bootstrap"]["n"]
BOOT_SEED = CONFIG["bootstrap"]["seed"]

# name -> (file, filters, family, description)
SOURCES = {
    "Structured LR (01)": (OLD_RESULTS / "01_structured_features_multiclass_baseline/oof_predictions.csv", {"model": "LR"}, "structured", "01, log-loss tuned, Oct-14 version"),
    "Structured XGB (01)": (OLD_RESULTS / "01_structured_features_multiclass_baseline/oof_predictions.csv", {"model": "XGBoost"}, "structured", "01, log-loss tuned; late-fusion input"),
    "Structured RF (01)": (OLD_RESULTS / "01_structured_features_multiclass_baseline/oof_predictions.csv", {"model": "RF"}, "structured", "01, log-loss tuned"),
    "Structured LR (05 M0)": (OLD_RESULTS / "05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M0-LR"}, "structured", "05 M0-LR, AUROC tuned, Sep-30 version"),
    "Structured XGB (05 M0)": (OLD_RESULTS / "05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M0-XGB"}, "structured", "05 M0-XGB, log-loss tuned, Sep-30 version"),
    "Notes XGB (03)": (OLD_RESULTS / "03_multiclass_prediction_clinicalbert/oof_predictions.csv", {"strategy": "full_attention", "model": "XGBoost"}, "text", "03 task-adapted ClinicalBERT full_attention + XGB; late-fusion input"),
    "M3 Projected (05)": (OLD_RESULTS / "05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M3"}, "neural-ref", "05 M3, AUROC tuned"),
    "M4 Adaptive gated (05)": (OLD_RESULTS / "05_multiclass_multimodal_fusion/oof_predictions.csv", {"model": "M4"}, "neural-ref", "05 M4, AUROC tuned"),
    "L0 Fixed 50/50": (RESULTS_DIR / "02_late_fusion/oof_predictions_fixed_L0.csv", {"model": "L0"}, "late", "Struct XGB + Notes XGB, no parameters"),
    "L0-LR Fixed 50/50 (sens.)": (RESULTS_DIR / "02_late_fusion/oof_predictions_fixed_L0.csv", {"model": "L0-LR"}, "late", "Struct LR + Notes XGB, no parameters"),
    "L1 Learned weight": (RESULTS_DIR / "02_late_fusion/oof_predictions_clean.csv", {"model": "L1"}, "late", "alpha from clean nested inner OOF"),
    "L2 Logit stacking": (RESULTS_DIR / "02_late_fusion/oof_predictions_clean.csv", {"model": "L2"}, "late", "ridge logit stacking from clean nested inner OOF"),
    "M4-LL (control)": (RESULTS_DIR / "03_neural_fusion/oof_predictions_M4-LL.csv", {"model": "M4-LL"}, "neural-new", "M4 architecture, log-loss protocol"),
    "N1 Residual gated": (RESULTS_DIR / "03_neural_fusion/oof_predictions_N1.csv", {"model": "N1"}, "neural-new", "residual adaptive weighted fusion"),
    "N2 Cross-attention": (RESULTS_DIR / "03_neural_fusion/oof_predictions_N2.csv", {"model": "N2"}, "neural-new", "structured-query cross-attention over frozen chunks"),
    "L1-naive (leaky diag.)": (RESULTS_DIR / "02_late_fusion/oof_predictions_naive.csv", {"model": "L1-naive"}, "diagnostic", "alpha learned on label-contaminated inner text OOF"),
    "L2-naive (leaky diag.)": (RESULTS_DIR / "02_late_fusion/oof_predictions_naive.csv", {"model": "L2-naive"}, "diagnostic", "stacking on label-contaminated inner text OOF"),
}
NEW_MODELS = ["L0 Fixed 50/50", "L0-LR Fixed 50/50 (sens.)", "L1 Learned weight", "L2 Logit stacking",
              "M4-LL (control)", "N1 Residual gated", "N2 Cross-attention"]
FIG_MODELS = ["Structured LR (05 M0)", "Structured XGB (01)", "Notes XGB (03)", "M3 Projected (05)",
              "M4 Adaptive gated (05)", "L0 Fixed 50/50", "L0-LR Fixed 50/50 (sens.)", "L1 Learned weight",
              "L2 Logit stacking", "M4-LL (control)", "N1 Residual gated", "N2 Cross-attention"]


def load_all(ids):
    probs, meta = {}, {}
    for name, (path, filters, family, desc) in SOURCES.items():
        if not path.exists():
            print(f"skip (missing): {name}")
            continue
        frame = pd.read_csv(path, dtype={"PATID": str, "PATENCCSNID": str})
        for key, value in filters.items():
            frame = frame[frame[key] == value]
        if len(frame) != len(ids):
            print(f"skip (incomplete {len(frame)}): {name}")
            continue
        probs[name] = frame.set_index("PATENCCSNID").loc[ids, PROB_COLS].to_numpy(float)
        meta[name] = {"family": family, "description": desc, "source": str(path.relative_to(path.parents[2]))}
    return probs, meta


def boot_indices(groups):
    rng = np.random.default_rng(BOOT_SEED)
    uniq = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in uniq}
    for _ in range(B):
        yield np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq), replace=True)])


def strongest_structured(probs, y):
    cands = {n: metric_values(y, p)["AUROC_4c"] for n, p in probs.items() if SOURCES[n][2] == "structured"}
    return max(cands, key=cands.get), cands


def icd_negative_table(cohort, probs):
    y = cohort["class_id"].to_numpy()
    icd = cohort["icd_opioid_positive"].to_numpy()
    neg_related = (y > 0) & (icd == 0)
    nonrel = y == 0
    rows = []
    for name, p in probs.items():
        pred = p.argmax(1)
        rows.append({
            "model": name,
            "n_icd_negative_opioid_related": int(neg_related.sum()),
            "correct_phenotype_recovered": int((pred[neg_related] == y[neg_related]).sum()),
            "correct_phenotype_rate": float((pred[neg_related] == y[neg_related]).mean()),
            "any_opioid_recovered": int((pred[neg_related] > 0).sum()),
            "any_opioid_rate": float((pred[neg_related] > 0).mean()),
            **{f"correct_in_{c}": f"{int((pred[neg_related & (y == i)] == i).sum())}/{int((neg_related & (y == i)).sum())}"
               for i, c in enumerate(["non_related", "related_no_overdose", "overdose_unintentional", "overdose_intentional"]) if i > 0},
            "n_true_non_related": int(nonrel.sum()),
            "false_positive_opioid": int((pred[nonrel] > 0).sum()),
            "false_positive_rate": float((pred[nonrel] > 0).mean()),
            "false_positive_among_icd_negative_non_related": f"{int((pred[nonrel & (icd == 0)] > 0).sum())}/{int((nonrel & (icd == 0)).sum())}",
            "false_positive_among_icd_positive_non_related": f"{int((pred[nonrel & (icd == 1)] > 0).sum())}/{int((nonrel & (icd == 1)).sum())}",
        })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, _, _ = load_cohort()
    ids, y = cohort["PATENCCSNID"].to_numpy(), cohort["class_id"].to_numpy()
    groups, fold_ids = cohort["PATID"].to_numpy(), cohort["outer_fold"].to_numpy()
    probs, meta = load_all(ids)
    names = list(probs)
    best_struct, struct_cands = strongest_structured(probs, y)
    refs = {"L0": "L0 Fixed 50/50", "M4": "M4 Adaptive gated (05)", "BestStructured": best_struct,
            "StructXGB01": "Structured XGB (01)"}

    point = {n: metric_values(y, probs[n]) for n in names}
    boot = {n: [] for n in names}
    for idx in boot_indices(groups):
        if len(np.unique(y[idx])) < 4:
            continue
        for n in names:
            boot[n].append(metric_values(y[idx], probs[n][idx]))
    boot = {n: pd.DataFrame(v) for n, v in boot.items()}
    n_valid = len(next(iter(boot.values())))

    table = []
    for n in names:
        row = {"model": n, "family": meta[n]["family"], "description": meta[n]["description"], "n": len(y)}
        for m in METRICS:
            row[m] = point[n][m]
            row[f"{m}_lo"], row[f"{m}_hi"] = boot[n][m].quantile([0.025, 0.975]).to_numpy()
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(OUT / "table_performance_comparison.csv", index=False)

    paired = []
    for new in NEW_MODELS + ["M3 Projected (05)", "M4 Adaptive gated (05)", "L1-naive (leaky diag.)", "L2-naive (leaky diag.)"]:
        if new not in probs:
            continue
        for ref_key, ref in refs.items():
            if ref not in probs or ref == new:
                continue
            for m in METRICS:
                d = boot[new][m].to_numpy() - boot[ref][m].to_numpy()
                paired.append({
                    "model": new, "reference": ref, "reference_role": ref_key, "metric": m,
                    "diff": point[new][m] - point[ref][m],
                    "ci_lo": float(np.quantile(d, 0.025)), "ci_hi": float(np.quantile(d, 0.975)),
                    "p_boot_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                    "n_boot": len(d),
                })
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / "paired_bootstrap_differences.csv", index=False)

    fold_rows = []
    for n in names:
        for k in range(5):
            te = fold_ids == k
            fold_rows.append({"model": n, "outer_fold": k, "n": int(te.sum()), **metric_values(y[te], probs[n][te])})
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT / "per_fold_metrics.csv", index=False)
    fold_diff = []
    for new in NEW_MODELS:
        if new not in probs:
            continue
        for ref_key, ref in refs.items():
            if ref not in probs or ref == new:
                continue
            a = fold_df[fold_df.model == new].set_index("outer_fold")
            b = fold_df[fold_df.model == ref].set_index("outer_fold")
            for k in range(5):
                fold_diff.append({"model": new, "reference": ref, "reference_role": ref_key, "outer_fold": k,
                                  **{f"d_{m}": a.loc[k, m] - b.loc[k, m] for m in METRICS}})
    pd.DataFrame(fold_diff).to_csv(OUT / "per_fold_paired_differences.csv", index=False)

    # ED vs Inpatient (outpatient n=11 reported separately); evaluation only.
    sub_rows = []
    for setting in ["ED", "Inpatient", "Outpatient"]:
        mask = (cohort["care_setting"] == setting).to_numpy()
        for n in names:
            row = {"care_setting": setting, "model": n, "n": int(mask.sum()),
                   "class_counts": json.dumps(np.bincount(y[mask], minlength=4).tolist())}
            row.update(metric_values(y[mask], probs[n][mask]))
            sub_rows.append(row)
    pd.DataFrame(sub_rows).to_csv(OUT / "subgroup_ED_vs_inpatient.csv", index=False)

    icd = icd_negative_table(cohort, probs)
    icd.to_csv(OUT / "icd_negative_recovery_and_false_positives.csv", index=False)

    # ------------------------------------------------------------- figure
    fig_models = [m for m in FIG_MODELS if m in probs]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(fig_models) + 1.6), sharey=True)
    ypos = np.arange(len(fig_models))[::-1]
    colors = {"structured": "#7f7f7f", "text": "#8c564b", "neural-ref": "#1f77b4", "late": "#2ca02c", "neural-new": "#d62728"}
    tab = table.set_index("model")
    for ax, metric, title in [(axes[0], "AUROC_4c", "Four-class macro AUROC"), (axes[1], "AUPRC_4c", "Four-class macro AUPRC")]:
        for yp, m in zip(ypos, fig_models):
            r = tab.loc[m]
            ax.errorbar(r[metric], yp, xerr=[[r[metric] - r[f"{metric}_lo"]], [r[f"{metric}_hi"] - r[metric]]],
                        fmt="o", color=colors[meta[m]["family"]], capsize=3, ms=5)
            ax.text(r[f"{metric}_hi"] + 0.004, yp, f"{r[metric]:.3f}", va="center", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    ax = axes[2]
    pl = paired[(paired.reference_role == "L0")]
    for yp, m in zip(ypos, fig_models):
        if m == "L0 Fixed 50/50":
            ax.plot([0], [yp], "k|", ms=12)
            continue
        for metric, offset, marker in [("AUROC_4c", 0.14, "o"), ("AUPRC_4c", -0.14, "s")]:
            r = pl[(pl.model == m) & (pl.metric == metric)]
            if r.empty:
                r = None
                d = boot[m][metric].to_numpy() - boot["L0 Fixed 50/50"][metric].to_numpy()
                diff, lo, hi = point[m][metric] - point["L0 Fixed 50/50"][metric], np.quantile(d, 0.025), np.quantile(d, 0.975)
            else:
                diff, lo, hi = r.iloc[0][["diff", "ci_lo", "ci_hi"]]
            ax.errorbar(diff, yp + offset, xerr=[[diff - lo], [hi - diff]], fmt=marker, ms=4, capsize=2,
                        color="#1f77b4" if metric == "AUROC_4c" else "#ff7f0e",
                        label=("ΔAUROC" if metric == "AUROC_4c" else "ΔAUPRC") if yp == ypos[0] else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("Paired difference vs L0 (patient bootstrap 95% CI)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(fig_models, fontsize=8)
    fig.suptitle("Multimodal fusion benchmark (721 encounters, patient-disjoint 5-fold outer CV)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig_fusion_benchmark.{ext}", dpi=300, bbox_inches="tight")

    (OUT / "evaluation_summary.json").write_text(json.dumps({
        "n_bootstrap_requested": B, "n_bootstrap_valid": n_valid, "bootstrap_unit": "PATID", "bootstrap_seed": BOOT_SEED,
        "strongest_structured_only_baseline": best_struct,
        "strongest_structured_selection_rule": "highest pooled four-class macro AUROC among stored structured-only OOF",
        "structured_candidates_auroc": struct_cands, "models": meta,
    }, indent=2))
    cols = ["model", "AUROC_4c", "AUPRC_4c", "BalAcc", "MacroF1", "LogLoss", "AUROC_3p", "AUPRC_3p"]
    print(table[cols].round(4).to_string(index=False))
    print("strongest structured:", best_struct)
    print(paired[paired.metric.isin(["AUROC_4c", "AUPRC_4c", "LogLoss"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
