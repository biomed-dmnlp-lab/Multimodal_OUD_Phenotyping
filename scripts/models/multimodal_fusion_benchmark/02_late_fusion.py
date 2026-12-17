"""Late fusion of structured XGBoost (01) and task-adapted ClinicalBERT XGBoost (03).

L0   : fixed 50/50 probability averaging of the stored outer-test OOF predictions.
L0-LR: sensitivity, fixed 50/50 of structured LR (01) + notes XGBoost (03).
L1   : P = (1-a) Ps + a Pt, single global a in [0,1] learned per outer fold on inner OOF.
L2   : P = softmax(b + bs log Ps + bt log Pt), ridge on (bs, bt), lambda chosen by grouped CV
       inside the inner-OOF meta-set.

Inner OOF (outer-training only) are produced by refitting each base model with its stored
fold-k hyperparameters on inner-train(k, j) and predicting inner-val(k, j):
  --text-source clean : text embeddings from the nested re-cross-fit (encoder never saw
                        inner-val(k, j) labels)            -> primary L1/L2
  --text-source naive : text embeddings from the outer-fold-k encoder (trained on ~75% of
                        outer-train labels)                 -> leakage diagnostic only
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold

from base_models import fit_structured, fit_text, load_params
from common import (
    CONFIG, NESTED_ROOT, OLD_RESULTS, PROB_COLS, RESULTS_DIR, SEED, inner_splits,
    load_cohort, load_text_embeddings, mc_log_loss, metric_values, outer_splits,
    outer_text_embeddings, write_json,
)

OUT = RESULTS_DIR / "02_late_fusion"
CLIP = CONFIG["late_fusion"]["prob_clip"]
ALPHAS = np.round(np.arange(0, 1 + 1e-9, CONFIG["late_fusion"]["L1_alpha_grid_step"]), 4)
LAMBDAS = CONFIG["late_fusion"]["L2_ridge_lambda_grid"]


def stored_oof(path, ids, **filters):
    frame = pd.read_csv(OLD_RESULTS / path, dtype={"PATID": str, "PATENCCSNID": str})
    for key, value in filters.items():
        frame = frame[frame[key] == value]
    return frame.set_index("PATENCCSNID").loc[ids, PROB_COLS].to_numpy(float)


def oof_frame(cohort, prob, model):
    frame = cohort[["PATID", "PATENCCSNID", "outer_fold"]].copy()
    frame["model"] = model
    frame["true_class_id"] = cohort["class_id"].to_numpy()
    frame["predicted_class_id"] = prob.argmax(1)
    frame[PROB_COLS] = prob
    return frame


# ------------------------------------------------------------------ L1 / L2
def fit_l1(ps, pt, y):
    losses = [mc_log_loss(y, (1 - a) * ps + a * pt) for a in ALPHAS]
    return float(ALPHAS[int(np.argmin(losses))]), losses


def _l2_logits(theta, lps, lpt):
    b = np.concatenate([[0.0], theta[:3]])
    return b + theta[3] * lps + theta[4] * lpt


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_l2_fixed(ps, pt, y, lam):
    lps, lpt = np.log(np.clip(ps, CLIP, 1)), np.log(np.clip(pt, CLIP, 1))
    onehot = np.eye(4)[y]

    def objective(theta):
        z = _l2_logits(theta, lps, lpt)
        p = _softmax(z)
        loss = -np.mean(np.sum(onehot * np.log(np.clip(p, 1e-15, 1)), 1)) + lam * (theta[3] ** 2 + theta[4] ** 2)
        g = (p - onehot) / len(y)
        grad = np.concatenate([g[:, 1:].sum(0), [np.sum(g * lps) + 2 * lam * theta[3], np.sum(g * lpt) + 2 * lam * theta[4]]])
        return loss, grad

    res = minimize(objective, x0=np.array([0, 0, 0, 0.5, 0.5]), jac=True, method="L-BFGS-B")
    return res.x


def predict_l2(theta, ps, pt):
    return _softmax(_l2_logits(theta, np.log(np.clip(ps, CLIP, 1)), np.log(np.clip(pt, CLIP, 1))))


def fit_l2(ps, pt, y, groups, outer_fold):
    """Select ridge lambda by patient-grouped 3-fold CV on the inner-OOF meta-set, then refit."""
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 1000 + outer_fold)
    cv = {}
    for lam in LAMBDAS:
        losses = []
        for tr, va in splitter.split(ps, y, groups):
            theta = fit_l2_fixed(ps[tr], pt[tr], y[tr], lam)
            losses.append(mc_log_loss(y[va], predict_l2(theta, ps[va], pt[va])))
        cv[lam] = float(np.mean(losses))
    best = min(cv, key=cv.get)
    return fit_l2_fixed(ps, pt, y, best), best, cv


# ------------------------------------------------------------------ inner OOF
def inner_oof(cohort, structured, source):
    ids = cohort["PATENCCSNID"].to_numpy()
    y = cohort["class_id"].to_numpy()
    groups = cohort["PATID"].to_numpy()
    s_params, t_params = load_params("structured_xgb"), load_params("notes_xgb")
    rows = []
    for k, (tr, _) in enumerate(outer_splits(cohort["outer_fold"].to_numpy())):
        outer_text = outer_text_embeddings(ids, k) if source == "naive" else None
        for j, (itr, iva) in enumerate(inner_splits(tr, y, groups, k)):
            ps = fit_structured(s_params[k], structured[itr], y[itr], SEED + k * 100 + j).predict_proba(structured[iva])
            if source == "naive":
                text = outer_text
            else:
                text = load_text_embeddings(
                    NESTED_ROOT / f"outer_{k}" / f"inner_{j}" / "full_attention" / "encounter_embeddings_full_attention.parquet", ids,
                )
            pt = fit_text(t_params[k], text[itr], y[itr], SEED + k + j).predict_proba(text[iva])
            frame = cohort.iloc[iva][["PATID", "PATENCCSNID"]].copy()
            frame["outer_fold"], frame["inner_fold"], frame["true_class_id"] = k, j, y[iva]
            frame[[f"s_{c}" for c in PROB_COLS]] = ps
            frame[[f"t_{c}" for c in PROB_COLS]] = pt
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-source", choices=["clean", "naive"], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, structured, _ = load_cohort()
    ids, y = cohort["PATENCCSNID"].to_numpy(), cohort["class_id"].to_numpy()
    fold_ids = cohort["outer_fold"].to_numpy()

    ps_out = stored_oof("01_structured_features_multiclass_baseline/oof_predictions.csv", ids, model="XGBoost")
    plr_out = stored_oof("01_structured_features_multiclass_baseline/oof_predictions.csv", ids, model="LR")
    pt_out = stored_oof("03_multiclass_prediction_clinicalbert/oof_predictions.csv", ids, strategy="full_attention", model="XGBoost")

    fixed = pd.concat([
        oof_frame(cohort, 0.5 * ps_out + 0.5 * pt_out, "L0"),
        oof_frame(cohort, 0.5 * plr_out + 0.5 * pt_out, "L0-LR"),
    ], ignore_index=True)
    fixed.to_csv(OUT / "oof_predictions_fixed_L0.csv", index=False)
    frames = []

    inner_path = OUT / f"inner_oof_base_predictions_{args.text_source}.csv"
    inner = inner_oof(cohort, structured, args.text_source)
    inner.to_csv(inner_path, index=False)

    tag = "" if args.text_source == "clean" else "-naive"
    l1 = np.zeros_like(ps_out)
    l2 = np.zeros_like(ps_out)
    weights = []
    for k in range(5):
        sub = inner[inner["outer_fold"] == k]
        ips = sub[[f"s_{c}" for c in PROB_COLS]].to_numpy()
        ipt = sub[[f"t_{c}" for c in PROB_COLS]].to_numpy()
        iy = sub["true_class_id"].to_numpy()
        alpha, _ = fit_l1(ips, ipt, iy)
        theta, lam, cv = fit_l2(ips, ipt, iy, sub["PATID"].to_numpy(), k)
        te = fold_ids == k
        l1[te] = (1 - alpha) * ps_out[te] + alpha * pt_out[te]
        l2[te] = predict_l2(theta, ps_out[te], pt_out[te])
        weights.append({
            "outer_fold": k, "text_source": args.text_source, "n_inner_oof": len(sub),
            "L1_alpha_text": alpha,
            "L2_lambda": lam, "L2_beta_struct": theta[3], "L2_beta_text": theta[4],
            "L2_b_non_related": 0.0, "L2_b_related_no_overdose": theta[0],
            "L2_b_overdose_unintentional": theta[1], "L2_b_overdose_intentional": theta[2],
            "L2_cv_logloss_by_lambda": cv,
            "inner_oof_struct": metric_values(iy, ips),
            "inner_oof_text": metric_values(iy, ipt),
            "inner_oof_L0": metric_values(iy, 0.5 * ips + 0.5 * ipt),
        })
    frames += [oof_frame(cohort, l1, f"L1{tag}"), oof_frame(cohort, l2, f"L2{tag}")]
    oof = pd.concat(frames, ignore_index=True)
    oof.to_csv(OUT / f"oof_predictions_{args.text_source}.csv", index=False)
    flat = pd.json_normalize(weights, sep=".")
    flat.to_csv(OUT / f"learned_weights_{args.text_source}.csv", index=False)
    write_json(OUT / f"learned_weights_{args.text_source}.json", weights)
    for model, frame in pd.concat([fixed, oof]).groupby("model", sort=False):
        print(model, {k: round(v, 4) for k, v in metric_values(frame["true_class_id"].to_numpy(), frame[PROB_COLS].to_numpy()).items()})
    print(flat[["outer_fold", "L1_alpha_text", "L2_lambda", "L2_beta_struct", "L2_beta_text",
                "inner_oof_struct.AUROC_4c", "inner_oof_text.AUROC_4c", "inner_oof_text.LogLoss"]].to_string(index=False))


if __name__ == "__main__":
    main()
