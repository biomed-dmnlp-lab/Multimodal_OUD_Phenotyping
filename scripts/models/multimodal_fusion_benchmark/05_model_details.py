"""Part 5 tables: L1 weights, L2 coefficients, neural parameter counts / epochs / stability / cost,
and nested text re-cross-fit cost and inner-OOF quality (clean vs naive)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import NESTED_ROOT, RESULTS_DIR

OUT = RESULTS_DIR / "05_model_details"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in ("clean", "naive"):
        path = RESULTS_DIR / "02_late_fusion" / f"learned_weights_{source}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            keep = ["outer_fold", "text_source", "n_inner_oof", "L1_alpha_text", "L2_lambda", "L2_beta_struct",
                    "L2_beta_text", "L2_b_related_no_overdose", "L2_b_overdose_unintentional", "L2_b_overdose_intentional",
                    "inner_oof_struct.AUROC_4c", "inner_oof_struct.LogLoss", "inner_oof_text.AUROC_4c",
                    "inner_oof_text.LogLoss", "inner_oof_L0.AUROC_4c", "inner_oof_L0.LogLoss"]
            rows.append(frame[keep])
    if rows:
        weights = pd.concat(rows, ignore_index=True)
        summary = weights.groupby("text_source").agg(["mean", "std", "min", "max"]).drop(columns=["outer_fold", "n_inner_oof"], level=0)
        weights.to_csv(OUT / "late_fusion_learned_weights_by_fold.csv", index=False)
        summary.to_csv(OUT / "late_fusion_learned_weights_summary.csv")
        print(weights.round(3).to_string(index=False))

    neural = []
    for arch in ("M4-LL", "N1", "N2"):
        path = RESULTS_DIR / "03_neural_fusion" / f"fold_summary_{arch}.csv"
        if path.exists():
            neural.append(pd.read_csv(path))
    if neural:
        neural = pd.concat(neural, ignore_index=True)
        neural.to_csv(OUT / "neural_fold_details.csv", index=False)
        agg = neural.groupby("arch").agg(
            n_params_median=("n_params", "median"), n_params_min=("n_params", "min"), n_params_max=("n_params", "max"),
            final_epochs=("final_epochs", lambda s: json.dumps(s.tolist())),
            inner_logloss_mean=("best_inner_logloss", "mean"),
            outer_AUROC_seed_sd_mean=("outer_test_AUROC_4c_seed_sd", "mean"),
            outer_LogLoss_seed_sd_mean=("outer_test_LogLoss_seed_sd", "mean"),
            tune_minutes_total=("tune_sec", lambda s: s.sum() / 60),
            refit_sec_per_model_mean=("refit_sec_one_seed", "mean"),
        )
        agg.to_csv(OUT / "neural_summary.csv")
        print(agg.round(4).to_string())

    pair_states = sorted(NESTED_ROOT.glob("outer_*/inner_*/pair_state.json"))
    if pair_states:
        cost = []
        for path in pair_states:
            v = json.loads(path.read_text())
            cost.append({"outer_inner": f"{path.parts[-3].split('_')[1]}_{path.parts[-2].split('_')[1]}",
                         **{kk: v.get(kk) for kk in ("stage1_sec", "cache_sec", "attention_sec", "worker_pid")},
                         **{f"n_{s}": c for s, c in v["split_counts"].items()}})
        cost = pd.DataFrame(cost)
        cost.to_csv(OUT / "nested_text_crossfit_cost.csv", index=False)
        print(cost.to_string(index=False))
        print("total GPU hours:", np.round(cost[["stage1_sec", "cache_sec", "attention_sec"]].sum().sum() / 3600, 2))


if __name__ == "__main__":
    main()
