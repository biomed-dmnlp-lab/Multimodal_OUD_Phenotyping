"""Export the interpretability dataset for the final L2 logit-stacking model (09 benchmark).

Nothing is retrained. Inputs are the stored outer-fold OOF base predictions, the stored
fitted L2 parameters (learned_weights_clean.json) and the stored clean inner-OOF base
predictions (the stacker's own training inputs, outer-training encounters only).

Run:
      python scripts/interpretability/01_export_l2_interpretability.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCH_CODE = PROJECT_ROOT / "scripts" / "models" / "multimodal_fusion_benchmark"
BENCH = PROJECT_ROOT / "results" / "09_multimodal_fusion_benchmark"
OUT = PROJECT_ROOT / "results" / "12_multiclass_l2_stacking_interpretability"
sys.path.insert(0, str(BENCH_CODE))

from common import CONFIG, MULTICLASS_ORDER, PROB_COLS, load_cohort, metric_values  # noqa: E402

_spec = importlib.util.spec_from_file_location("late_fusion", BENCH_CODE / "02_late_fusion.py")
late_fusion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(late_fusion)

CLIP = late_fusion.CLIP
K = len(MULTICLASS_ORDER)
CLASS_IDX = {c: i for i, c in enumerate(MULTICLASS_ORDER)}
N_BOOT, BOOT_SEED = 2000, 2026
WEIGHTS_JSON = BENCH / "intermediate" / "02_late_fusion" / "learned_weights_clean.json"
INNER_OOF = BENCH / "intermediate" / "02_late_fusion" / "inner_oof_base_predictions_clean.csv"
FINAL_OOF = BENCH / "final" / "predictions" / "final_oof_predictions.csv"
T1 = BENCH / "final" / "tables" / "T1_performance_comparison.csv"
L2_LABEL = "L2 Logit stacking"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def stacker_input(prob):
    """Exact L2 input transform used by 02_late_fusion.predict_l2."""
    return np.log(np.clip(prob, CLIP, 1))


def l2_from_inputs(theta, ls, lt):
    return softmax(late_fusion._l2_logits(theta, ls, lt))


def theta_of(w):
    return np.array([w["L2_b_related_no_overdose"], w["L2_b_overdose_unintentional"],
                     w["L2_b_overdose_intentional"], w["L2_beta_struct"], w["L2_beta_text"]], float)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ------------------------------------------------------------------ bootstrap helpers
def boot_ci(values_s, values_n, rng):
    """Encounter-level bootstrap of mean|phi_S|, mean|phi_N| and the % shares (ratio of means)."""
    n = len(values_s)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    ms, mn = values_s[idx].mean(1), values_n[idx].mean(1)
    share = 100 * ms / (ms + mn)
    q = lambda a: np.percentile(a, [2.5, 97.5])  # noqa: E731
    return q(ms), q(mn), q(share), q(100 - share)


def summarise(frame, group_cols, rng):
    """frame: one row per encounter with abs_s, abs_n, phi_s, phi_n for one attribution target."""
    rows = []
    for key, g in frame.groupby(group_cols, sort=False):
        s, n_ = g["abs_s"].to_numpy(), g["abs_n"].to_numpy()
        ci_s, ci_n, ci_ps, ci_pn = boot_ci(s, n_, rng)
        ms, mn = s.mean(), n_.mean()
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        row.update({
            "n_encounters": len(g),
            "mean_abs_structured_shapley": ms, "mean_abs_structured_ci_low": ci_s[0], "mean_abs_structured_ci_high": ci_s[1],
            "mean_abs_note_shapley": mn, "mean_abs_note_ci_low": ci_n[0], "mean_abs_note_ci_high": ci_n[1],
            "structured_pct_share": 100 * ms / (ms + mn), "structured_pct_ci_low": ci_ps[0], "structured_pct_ci_high": ci_ps[1],
            "note_pct_share": 100 * mn / (ms + mn), "note_pct_ci_low": ci_pn[0], "note_pct_ci_high": ci_pn[1],
            "mean_signed_structured_shapley": g["phi_s"].mean(), "mean_signed_note_shapley": g["phi_n"].mean(),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, _, _ = load_cohort()
    ids = cohort["PATENCCSNID"].to_numpy()
    y = cohort["class_id"].to_numpy()
    folds = cohort["outer_fold"].to_numpy()
    n = len(ids)
    classes = np.array(MULTICLASS_ORDER)

    # ---------------------------------------------------------- base predictions (exact L2 inputs)
    ps = late_fusion.stored_oof("01_structured_features_multiclass_baseline/oof_predictions.csv", ids, model="XGBoost")
    pt = late_fusion.stored_oof("03_multiclass_prediction_clinicalbert/oof_predictions.csv", ids,
                                strategy="full_attention", model="XGBoost")
    ls, lt = stacker_input(ps), stacker_input(pt)

    weights = {int(w["outer_fold"]): w for w in json.loads(WEIGHTS_JSON.read_text())}
    assert sorted(weights) == list(range(5)) and all(w["text_source"] == "clean" for w in weights.values())
    thetas = {k: theta_of(weights[k]) for k in range(5)}

    # ---------------------------------------------------------- reference (absent-modality) inputs
    inner = pd.read_csv(INNER_OOF, dtype={"PATID": str, "PATENCCSNID": str})
    ref_s, ref_t, ref_checks = {}, {}, []
    for k in range(5):
        sub = inner[inner["outer_fold"] == k]
        train_ids, test_ids = set(ids[folds != k]), set(ids[folds == k])
        sub_ids = set(sub["PATENCCSNID"])
        leak = len(sub_ids & test_ids)
        ref_s[k] = stacker_input(sub[[f"s_{c}" for c in PROB_COLS]].to_numpy()).mean(0)
        ref_t[k] = stacker_input(sub[[f"t_{c}" for c in PROB_COLS]].to_numpy()).mean(0)
        ref_checks.append({
            "outer_fold": k, "n_reference_rows": len(sub), "n_unique_reference_encounters": len(sub_ids),
            "n_outer_train_encounters": len(train_ids), "reference_equals_outer_train_set": sub_ids == train_ids,
            "n_heldout_encounters_in_reference": leak,
            "n_heldout_patients_in_reference": len(set(sub["PATID"]) & set(cohort.loc[folds == k, "PATID"])),
        })
        assert leak == 0 and sub_ids == train_ids and len(sub) == len(sub_ids)

    # ---------------------------------------------------------- four coalition predictions
    f_sn, f_s_n0, f_s0_n, f_s0_n0, l2_logits = (np.zeros((n, K)) for _ in range(5))
    for k in range(5):
        te = folds == k
        th = thetas[k]
        S0 = np.broadcast_to(ref_s[k], ls[te].shape)
        N0 = np.broadcast_to(ref_t[k], lt[te].shape)
        l2_logits[te] = late_fusion._l2_logits(th, ls[te], lt[te])
        f_sn[te] = l2_from_inputs(th, ls[te], lt[te])
        f_s_n0[te] = l2_from_inputs(th, ls[te], N0)
        f_s0_n[te] = l2_from_inputs(th, S0, lt[te])
        f_s0_n0[te] = l2_from_inputs(th, S0, N0)
    phi_s = 0.5 * (f_s_n0 - f_s0_n0) + 0.5 * (f_sn - f_s0_n)
    phi_n = 0.5 * (f_s0_n - f_s0_n0) + 0.5 * (f_sn - f_s_n0)
    additivity_err = np.abs(phi_s + phi_n - (f_sn - f_s0_n0))

    # ---------------------------------------------------------- reproduction against reported L2
    final = pd.read_csv(FINAL_OOF, dtype={"PATID": str, "PATENCCSNID": str})
    stored = lambda m: final[final["model"] == m].set_index("PATENCCSNID").loc[ids]  # noqa: E731
    st_l2, st_s, st_t = stored(L2_LABEL), stored("Structured XGB (01)"), stored("Notes XGB (03)")
    assert (st_l2["outer_fold"].to_numpy() == folds).all() and (st_l2["true_class_id"].to_numpy() == y).all()
    assert (st_l2["PATID"].to_numpy() == cohort["PATID"].to_numpy()).all()
    t1 = pd.read_csv(T1)
    t1_row = t1[t1["model"] == L2_LABEL].iloc[0]
    recomputed = metric_values(y, f_sn)
    repro = {
        "max_abs_diff_L2_prob_vs_final_oof": float(np.abs(f_sn - st_l2[PROB_COLS].to_numpy()).max()),
        "L2_argmax_agreement_vs_final_oof": float((f_sn.argmax(1) == st_l2["predicted_class_id"].to_numpy()).mean()),
        "max_abs_diff_structured_prob_vs_final_oof": float(np.abs(ps - st_s[PROB_COLS].to_numpy()).max()),
        "max_abs_diff_note_prob_vs_final_oof": float(np.abs(pt - st_t[PROB_COLS].to_numpy()).max()),
        "outer_fold_assignment_identical_to_final_oof": True,
        "recomputed_metrics": recomputed,
        "reported_T1_metrics": {m: float(t1_row[m]) for m in recomputed},
        "max_abs_metric_diff_vs_T1": float(max(abs(recomputed[m] - float(t1_row[m])) for m in recomputed)),
    }

    # ---------------------------------------------------------- 2. master OOF table
    pred_s, pred_t, pred_l2 = ps.argmax(1), pt.argmax(1), f_sn.argmax(1)
    master = pd.DataFrame({
        "PATENCCSNID": ids, "PATID": cohort["PATID"].to_numpy(), "outer_fold": folds,
        "care_setting": cohort["care_setting"].to_numpy(),
        "true_class_id": y, "true_class": classes[y],
        "structured_pred_class_id": pred_s, "structured_pred_class": classes[pred_s],
        "note_pred_class_id": pred_t, "note_pred_class": classes[pred_t],
        "l2_pred_class_id": pred_l2, "l2_pred_class": classes[pred_l2],
    })
    for j, c in enumerate(MULTICLASS_ORDER):
        master[f"structured_prob_class{j}_{c}"] = ps[:, j]
        master[f"note_prob_class{j}_{c}"] = pt[:, j]
        master[f"l2_prob_class{j}_{c}"] = f_sn[:, j]
    for prefix, arr in (("structured_logprob_input", ls), ("note_logprob_input", lt), ("l2_logit", l2_logits)):
        for j, c in enumerate(MULTICLASS_ORDER):
            master[f"{prefix}_class{j}_{c}"] = arr[:, j]
    master.to_csv(OUT / "l2_oof_predictions.csv", index=False)

    # ---------------------------------------------------------- 3. coefficients
    coef_rows = []
    for k in range(5):
        th, w = thetas[k], weights[k]
        b = np.concatenate([[0.0], th[:3]])
        for oc in range(K):
            for mod, beta, pname in (("structured", th[3], "beta_struct"), ("note", th[4], "beta_text")):
                for ic in range(K):
                    coef_rows.append({
                        "outer_fold": k, "output_class_id": oc, "output_class": MULTICLASS_ORDER[oc],
                        "input_modality": mod, "input_class_id": ic, "input_class": MULTICLASS_ORDER[ic],
                        "input_representation": "log(clip(prob, 1e-6, 1))",
                        "coefficient": beta if ic == oc else 0.0,
                        "is_structural_zero": ic != oc,
                        "shared_parameter": pname if ic == oc else "",
                        "intercept": b[oc], "intercept_fixed_reference": oc == 0,
                        "ridge_lambda": w["L2_lambda"], "n_inner_oof_training_rows": w["n_inner_oof"],
                    })
    coef = pd.DataFrame(coef_rows)
    coef.to_csv(OUT / "l2_stacker_coefficients.csv", index=False)
    agg_cols = ["output_class_id", "output_class", "input_modality", "input_class_id", "input_class", "is_structural_zero"]
    summ = coef.groupby(agg_cols, sort=False).agg(
        coefficient_mean=("coefficient", "mean"), coefficient_sd=("coefficient", "std"),
        coefficient_min=("coefficient", "min"), coefficient_max=("coefficient", "max"),
        intercept_mean=("intercept", "mean"), intercept_sd=("intercept", "std"),
        intercept_min=("intercept", "min"), intercept_max=("intercept", "max"), n_folds=("outer_fold", "nunique"),
    ).reset_index()
    summ.to_csv(OUT / "l2_stacker_coefficients_summary.csv", index=False)
    ratio = {k: thetas[k][3] / (thetas[k][3] + thetas[k][4]) for k in range(5)}

    # ---------------------------------------------------------- 4. Shapley long table
    rows_n = np.arange(n)
    pc_s, pc_n = np.abs(phi_s[rows_n, pred_l2]), np.abs(phi_n[rows_n, pred_l2])
    with np.errstate(invalid="ignore", divide="ignore"):
        share_s = pc_s / (pc_s + pc_n)
    long_rows = []
    for j, c in enumerate(MULTICLASS_ORDER):
        long_rows.append(pd.DataFrame({
            "PATENCCSNID": ids, "PATID": master["PATID"], "outer_fold": folds,
            "true_class_id": y, "true_class": master["true_class"],
            "l2_pred_class_id": pred_l2, "l2_pred_class": master["l2_pred_class"],
            "target_class_id": j, "target_class": c,
            "is_true_class": y == j, "is_predicted_class": pred_l2 == j,
            "full_prob_f_S_N": f_sn[:, j], "baseline_prob_f_S0_N0": f_s0_n0[:, j],
            "prob_f_S_N0": f_s_n0[:, j], "prob_f_S0_N": f_s0_n[:, j],
            "structured_shapley": phi_s[:, j], "note_shapley": phi_n[:, j],
            "abs_structured_shapley": np.abs(phi_s[:, j]), "abs_note_shapley": np.abs(phi_n[:, j]),
            "additivity_error": phi_s[:, j] + phi_n[:, j] - (f_sn[:, j] - f_s0_n0[:, j]),
            "pred_class_structured_share": share_s, "pred_class_note_share": 1 - share_s,
        }))
    shap_long = pd.concat(long_rows, ignore_index=True).sort_values(
        ["outer_fold", "PATENCCSNID", "target_class_id"]).reset_index(drop=True)
    shap_long.to_csv(OUT / "l2_modality_shapley_oof.csv", index=False)

    # ---------------------------------------------------------- 5. aggregate attribution
    rng = np.random.default_rng(BOOT_SEED)
    enc = master[["PATENCCSNID", "true_class", "l2_pred_class"]].copy()

    def target_frame(name):
        f = enc.copy()
        if name in ("predicted_class", "true_class"):
            sel = pred_l2 if name == "predicted_class" else y
            f["phi_s"], f["phi_n"] = phi_s[rows_n, sel], phi_n[rows_n, sel]
            f["abs_s"], f["abs_n"] = np.abs(f["phi_s"]), np.abs(f["phi_n"])
        elif name == "all_classes_mean":
            f["phi_s"], f["phi_n"] = phi_s.mean(1), phi_n.mean(1)  # signed mean is 0 by construction
            f["abs_s"], f["abs_n"] = np.abs(phi_s).mean(1), np.abs(phi_n).mean(1)
        else:
            j = CLASS_IDX[name.removeprefix("class:")]
            f["phi_s"], f["phi_n"] = phi_s[:, j], phi_n[:, j]
            f["abs_s"], f["abs_n"] = np.abs(phi_s[:, j]), np.abs(phi_n[:, j])
        f["attribution_target"] = name
        return f

    targets_main = ["predicted_class", "true_class", "all_classes_mean"]
    targets_global = targets_main + [f"class:{c}" for c in MULTICLASS_ORDER]
    glob = pd.concat([summarise(target_frame(t), ["attribution_target"], rng) for t in targets_global], ignore_index=True)
    valid = np.isfinite(share_s)
    bs = 100 * share_s[valid][rng.integers(0, valid.sum(), size=(N_BOOT, valid.sum()))].mean(1)
    m = glob["attribution_target"] == "predicted_class"
    for col, val in (("mean_encounter_structured_share_pct", 100 * share_s[valid].mean()),
                     ("mean_encounter_structured_share_ci_low", np.percentile(bs, 2.5)),
                     ("mean_encounter_structured_share_ci_high", np.percentile(bs, 97.5))):
        glob[col] = np.nan
        glob.loc[m, col] = val
    glob.to_csv(OUT / "l2_modality_attribution_global.csv", index=False)

    for gcol, fname in (("true_class", "l2_modality_attribution_by_true_class.csv"),
                        ("l2_pred_class", "l2_modality_attribution_by_predicted_class.csv")):
        tab = pd.concat([summarise(target_frame(t), ["attribution_target", gcol], rng) for t in targets_main],
                        ignore_index=True)
        tab["_t"] = tab["attribution_target"].map({t: i for i, t in enumerate(targets_main)})
        tab["_c"] = tab[gcol].map(CLASS_IDX)
        tab.sort_values(["_t", "_c"]).drop(columns=["_t", "_c"]).to_csv(OUT / fname, index=False)

    # ---------------------------------------------------------- 6. disagreement
    s_ok, t_ok, l_ok = pred_s == y, pred_t == y, pred_l2 == y
    cat = np.select([s_ok & t_ok, s_ok & ~t_ok, ~s_ok & t_ok],
                    ["both_correct", "structured_correct_note_wrong", "structured_wrong_note_correct"], "both_wrong")
    same = pred_s == pred_t
    l2_match = np.select([(pred_l2 == pred_s) & (pred_l2 == pred_t), pred_l2 == pred_s, pred_l2 == pred_t],
                         ["both", "structured_only", "note_only"], "neither")
    dis = pd.DataFrame({
        "PATENCCSNID": ids, "PATID": master["PATID"], "outer_fold": folds,
        "true_class_id": y, "true_class": master["true_class"],
        "structured_pred_class_id": pred_s, "structured_pred_class": master["structured_pred_class"],
        "structured_confidence": ps.max(1), "structured_prob_true_class": ps[rows_n, y],
        "note_pred_class_id": pred_t, "note_pred_class": master["note_pred_class"],
        "note_confidence": pt.max(1), "note_prob_true_class": pt[rows_n, y],
        "l2_pred_class_id": pred_l2, "l2_pred_class": master["l2_pred_class"],
        "l2_confidence": f_sn.max(1), "l2_prob_true_class": f_sn[rows_n, y],
        "structured_correct": s_ok, "note_correct": t_ok, "l2_correct": l_ok,
        "base_correctness_category": cat, "base_models_same_class": same,
        "l2_prediction_matches": l2_match,
        "l2_recovered": l_ok & ~(s_ok & t_ok), "l2_lost": ~l_ok & (s_ok | t_ok),
        "pred_class_structured_share": share_s,
    })
    dis.to_csv(OUT / "l2_disagreement_oof.csv", index=False)

    def dsum(g, denom):
        e = len(g) == 0
        return {
            "n": len(g), "proportion": len(g) / denom if denom else np.nan,
            "n_l2_correct": int(g["l2_correct"].sum()), "l2_accuracy": np.nan if e else g["l2_correct"].mean(),
            "structured_accuracy": np.nan if e else g["structured_correct"].mean(),
            "note_accuracy": np.nan if e else g["note_correct"].mean(),
            "n_recovered_by_l2": int(g["l2_recovered"].sum()), "n_lost_by_l2": int(g["l2_lost"].sum()),
            "n_recovered_vs_structured": int((g["l2_correct"] & ~g["structured_correct"]).sum()),
            "n_lost_vs_structured": int((~g["l2_correct"] & g["structured_correct"]).sum()),
            "n_recovered_vs_note": int((g["l2_correct"] & ~g["note_correct"]).sum()),
            "n_lost_vs_note": int((~g["l2_correct"] & g["note_correct"]).sum()),
            "n_l2_matches_both": int((g["l2_prediction_matches"] == "both").sum()),
            "n_l2_matches_structured_only": int((g["l2_prediction_matches"] == "structured_only").sum()),
            "n_l2_matches_note_only": int((g["l2_prediction_matches"] == "note_only").sum()),
            "n_l2_matches_neither": int((g["l2_prediction_matches"] == "neither").sum()),
            "median_l2_confidence": np.nan if e else g["l2_confidence"].median(),
        }

    cats = ["both_correct", "structured_correct_note_wrong", "structured_wrong_note_correct", "both_wrong"]
    rows = []
    for tc in ["all"] + MULTICLASS_ORDER:
        pop = dis if tc == "all" else dis[dis["true_class"] == tc]
        denom = len(pop)
        rows.append({"true_class": tc, "grouping": "total", "category": "all", **dsum(pop, denom)})
        for c in cats:
            rows.append({"true_class": tc, "grouping": "base_correctness", "category": c,
                         **dsum(pop[pop["base_correctness_category"] == c], denom)})
        for lab, msk in (("base_models_agree", pop["base_models_same_class"]),
                         ("base_models_disagree", ~pop["base_models_same_class"])):
            rows.append({"true_class": tc, "grouping": "agreement", "category": lab, **dsum(pop[msk], denom)})
        for c, lab, val in (("both_correct", "agree", True), ("structured_correct_note_wrong", "disagree", False),
                            ("structured_wrong_note_correct", "disagree", False),
                            ("both_wrong", "agree", True), ("both_wrong", "disagree", False)):
            g = pop[(pop["base_correctness_category"] == c) & (pop["base_models_same_class"] == val)]
            rows.append({"true_class": tc, "grouping": "base_correctness_x_agreement",
                         "category": f"{c}|{lab}", **dsum(g, denom)})
    pd.DataFrame(rows).to_csv(OUT / "l2_disagreement_summary.csv", index=False)

    # ---------------------------------------------------------- validation
    pat_folds = cohort.groupby("PATID")["outer_fold"].nunique()
    validation = {
        "n_encounters": int(n), "n_unique_encounters": int(master["PATENCCSNID"].nunique()),
        "each_encounter_exactly_once": bool(n == 721 and master["PATENCCSNID"].is_unique),
        "n_patients": int(cohort["PATID"].nunique()),
        "n_patients_crossing_outer_folds": int((pat_folds > 1).sum()),
        "encounters_per_fold": {int(k): int(v) for k, v in pd.Series(folds).value_counts().sort_index().items()},
        **repro,
        "max_abs_rowsum_minus_1": {
            "structured": float(np.abs(ps.sum(1) - 1).max()), "note": float(np.abs(pt.sum(1) - 1).max()),
            "l2_f_S_N": float(np.abs(f_sn.sum(1) - 1).max()), "f_S_N0": float(np.abs(f_s_n0.sum(1) - 1).max()),
            "f_S0_N": float(np.abs(f_s0_n.sum(1) - 1).max()), "f_S0_N0": float(np.abs(f_s0_n0.sum(1) - 1).max()),
        },
        "max_abs_shapley_additivity_error": float(additivity_err.max()),
        "max_abs_sum_over_classes_phi_structured": float(np.abs(phi_s.sum(1)).max()),
        "max_abs_sum_over_classes_phi_note": float(np.abs(phi_n.sum(1)).max()),
        "reference_construction_checks": ref_checks,
        "n_encounters_pred_class_share_undefined": int((~valid).sum()),
        "n_structured_probs_below_clip": int((ps < CLIP).sum()), "n_note_probs_below_clip": int((pt < CLIP).sum()),
    }
    (OUT / "validation_checks.json").write_text(json.dumps(validation, indent=2, default=_json_default))

    # ---------------------------------------------------------- 1. specification
    rel = lambda p: str(p.relative_to(PROJECT_ROOT))  # noqa: E731
    spec = {
        "final_model": f"{L2_LABEL} (09_multimodal_fusion_benchmark, text_source=clean)",
        "source_code": {
            "late_fusion": rel(BENCH_CODE / "02_late_fusion.py"),
            "functions": ["_l2_logits", "_softmax", "fit_l2_fixed", "fit_l2", "predict_l2", "inner_oof"],
            "base_model_refit": rel(BENCH_CODE / "base_models.py"),
            "config": rel(PROJECT_ROOT / "config" / "multimodal_fusion_benchmark" / "benchmark_config.json"),
        },
        "class_order": {i: c for i, c in enumerate(MULTICLASS_ORDER)},
        "structured_base_model": {
            "name": "Structured XGBoost (01)",
            "description": "XGBoost multi:softprob on the 74 structured EHR features with median imputation; hyperparameters tuned per outer fold (inner log loss; 01 rerun of Oct 14)",
            "outer_test_oof_source": "results/01_structured_features_multiclass_baseline/oof_predictions.csv [model=XGBoost]",
            "hyperparameters": "results/01_structured_features_multiclass_baseline/best_hyperparams.csv [model=XGBoost]",
            "label_in_final_oof": "Structured XGB (01)",
        },
        "note_base_model": {
            "name": "Notes XGBoost (03)",
            "description": "XGBoost multi:softprob on 768-d fold-specific task-adapted ClinicalBERT encounter embeddings (full_attention pooling)",
            "outer_test_oof_source": "results/03_multiclass_prediction_clinicalbert/oof_predictions.csv [strategy=full_attention, model=XGBoost]",
            "hyperparameters": "results/03_multiclass_prediction_clinicalbert/best_hyperparams.csv [strategy=full_attention, model=XGBoost]",
            "label_in_final_oof": "Notes XGB (03)",
        },
        "stacker_input_representation": {
            "transform": "log-probability z = log(clip(p, 1e-6, 1)), element-wise on each base model's 4 class probabilities",
            "is_probability": False, "is_logit": False, "is_log_probability": True,
            "renormalisation_after_clip": False, "prob_clip": CLIP,
            "dimensionality": 2 * K,
            "ordering": [f"structured_logprob_class{j}_{c}" for j, c in enumerate(MULTICLASS_ORDER)]
                        + [f"note_logprob_class{j}_{c}" for j, c in enumerate(MULTICLASS_ORDER)],
            "note": "Log-probabilities differ from multinomial logits only by a per-row constant that softmax ignores, so 'logit stacking' and log-probability stacking are equivalent here.",
        },
        "stacker": {
            "is_multinomial_logistic_regression": False,
            "model_class": "Constrained softmax (multinomial-logistic-type) model, not an unrestricted multinomial LR. "
                           "Output logit for class k: eta_k = b_k + beta_struct * z_struct_k + beta_text * z_text_k. "
                           "Each output class receives only its own class's log-probability from each modality, and the two slopes are shared across classes.",
            "equation": "P_L2 = softmax(b + beta_struct * log Ps + beta_text * log Pt), i.e. P_L2 proportional to exp(b) * Ps^beta_struct * Pt^beta_text (weighted geometric pooling)",
            "free_parameters": ["b_related_no_overdose", "b_overdose_unintentional", "b_overdose_intentional", "beta_struct", "beta_text"],
            "n_free_parameters": 5,
            "fixed_parameters": {"b_non_related": 0.0},
            "equivalent_full_coefficient_matrix": "4x8 = [beta_struct * I_4 | beta_text * I_4]; off-diagonal entries are structural zeros",
            "loss": "mean multiclass cross-entropy + lambda * (beta_struct^2 + beta_text^2); intercepts unpenalised",
            "optimizer": "scipy L-BFGS-B with analytic gradient, x0 = [0,0,0,0.5,0.5], unbounded",
            "regularisation": {
                "type": "L2 (ridge) on the two slopes only",
                "lambda_grid": CONFIG["late_fusion"]["L2_ridge_lambda_grid"],
                "lambda_selection": "patient-grouped StratifiedGroupKFold(3, shuffle, random_state=42+1000+outer_fold) on the inner-OOF meta-set, minimum mean log loss, then refit on the whole inner-OOF meta-set",
                "selected_lambda_by_fold": {k: weights[k]["L2_lambda"] for k in range(5)},
            },
            "class_weighting": "none",
            "preprocessing_before_stacking": "Only clip at 1e-6 and natural log. No standardisation, temperature scaling, Platt/isotonic calibration or renormalisation.",
            "gating": "None (no adaptive or per-encounter weights).",
            "stacker_training_data": "Clean nested inner-OOF base predictions for the outer-training encounters only (3 inner folds; structured XGB refit on inner-train; notes XGB on embeddings from nested re-cross-fitted ClinicalBERT encoders that never saw inner-validation labels).",
            "outer_test_inputs": "Stored outer-fold OOF predictions of the two base models (each fit on all outer-training encounters).",
        },
        "fitted_parameters_by_fold": {
            k: {"beta_struct": thetas[k][3], "beta_text": thetas[k][4],
                "intercepts": {MULTICLASS_ORDER[0]: 0.0, MULTICLASS_ORDER[1]: thetas[k][0],
                               MULTICLASS_ORDER[2]: thetas[k][1], MULTICLASS_ORDER[3]: thetas[k][2]},
                "lambda": weights[k]["L2_lambda"], "n_inner_oof_rows": weights[k]["n_inner_oof"],
                "beta_struct_over_beta_sum": ratio[k]}
            for k in range(5)
        },
        "storage": {
            "fitted_stackers": {"path": rel(WEIGHTS_JSON), "sha256": sha256(WEIGHTS_JSON),
                                "format": "JSON list (one entry per outer fold). No pickled model objects exist; each stacker is fully defined by theta = [b1, b2, b3, beta_struct, beta_text] stored at full float precision."},
            "fitted_stackers_csv": rel(BENCH / "intermediate" / "02_late_fusion" / "learned_weights_clean.csv"),
            "fitted_stackers_final_table": rel(BENCH / "final" / "tables" / "T6_late_fusion_learned_parameters_by_fold.csv"),
            "heldout_predictions": {"path": rel(FINAL_OOF), "model_label": L2_LABEL, "sha256": sha256(FINAL_OOF)},
            "heldout_predictions_raw": rel(BENCH / "intermediate" / "02_late_fusion" / "oof_predictions_clean.csv"),
            "stacker_training_inputs": {"path": rel(INNER_OOF), "sha256": sha256(INNER_OOF)},
            "reported_performance": rel(T1),
        },
        "fold_structure": {"source": "data/folds.csv", "sha256": CONFIG["folds_sha256"], "n_outer_folds": 5,
                           "patient_disjoint": True, "n_encounters": int(n), "n_patients": int(cohort["PATID"].nunique()),
                           "encounters_per_fold": validation["encounters_per_fold"]},
        "shapley_reference": {
            "definition": "Absent modality = mean stacker-input vector (per-class mean of clipped log-probabilities) over the fold's outer-training encounters, taken from the stacker's own training inputs (clean inner-OOF base predictions). One reference vector per modality per fold; no held-out encounter contributes.",
            "structured_reference_logprob_by_fold": {k: dict(zip(MULTICLASS_ORDER, ref_s[k])) for k in range(5)},
            "note_reference_logprob_by_fold": {k: dict(zip(MULTICLASS_ORDER, ref_t[k])) for k in range(5)},
        },
        "reproduction": repro,
    }
    (OUT / "l2_model_specification.json").write_text(json.dumps(spec, indent=2, default=_json_default))
    print(json.dumps({k: v for k, v in validation.items() if k != "reference_construction_checks"}, indent=1,
                     default=_json_default))


if __name__ == "__main__":
    main()
