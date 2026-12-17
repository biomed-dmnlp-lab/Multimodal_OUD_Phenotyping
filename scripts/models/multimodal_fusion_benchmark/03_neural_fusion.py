"""Neural fusion: N1 residual adaptive weighted fusion, N2 structured-guided cross-attention,
and M4-LL (original M4 architecture re-tuned under the same log-loss protocol, as control).

Protocol (mirrors 05 M3/M4 except the tuning/early-stopping metric, which is log loss for all
new models): per outer fold, Optuna TPE (seed 42+k, 50 trials) on the identical 3 inner
patient-grouped folds; each inner fit early-stops on inner-val log loss (patience 8, max 60);
final model refit on the full outer-train for the median best epoch of the best trial, seed
42+k, no access to outer-test. Balanced class-weighted CE, AdamW, grad-clip 1.0.
Text inputs are the frozen fold-k task-adapted ClinicalBERT artifacts (pooled full_attention
encounter embedding; for N2 also the chunk-level embeddings from the same fold-k encoder).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from common import (
    CONFIG, PROB_COLS, RESULTS_DIR, SEED, TEXT_OUTER_ROOT, inner_splits, load_cohort,
    mc_log_loss, metric_values, outer_splits, outer_text_embeddings, write_json,
)

NCFG = CONFIG["neural"]
OUT = RESULTS_DIR / "03_neural_fusion"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ models
class _Head(nn.Sequential):
    def __init__(self, in_dim, hidden_dim, dropout):
        super().__init__(nn.Dropout(dropout), nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden_dim, 4))


class M4Gated(nn.Module):
    """Identical to src/multiclass_multimodal_fusion.GatedFusion."""

    def __init__(self, n_s, n_t, p):
        super().__init__()
        d = p["fusion_dim"]
        self.s = nn.Sequential(nn.Linear(n_s, d), nn.ReLU())
        self.t = nn.Sequential(nn.Linear(n_t, d), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.head = _Head(d, p["hidden_dim"], p["dropout"])

    def forward(self, xs, xt, chunks=None, mask=None):
        hs, ht = self.s(xs), self.t(xt)
        g = self.gate(torch.cat((hs, ht), 1))
        self.last_gate = g.detach()
        return self.head(g * ht + (1 - g) * hs)


class N1ResidualGated(nn.Module):
    """z = W_o[h_s; h_t] + lambda * W_r h_g + b, h_g = g*h_t + (1-g)*h_s; same projections,
    gate and classifier head as M4."""

    def __init__(self, n_s, n_t, p):
        super().__init__()
        d = p["fusion_dim"]
        self.s = nn.Sequential(nn.Linear(n_s, d), nn.ReLU())
        self.t = nn.Sequential(nn.Linear(n_t, d), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.w_o = nn.Linear(2 * d, d)  # carries bias b
        self.w_r = nn.Linear(d, d, bias=False)
        self.lam = nn.Parameter(torch.tensor(1.0))
        self.head = _Head(d, p["hidden_dim"], p["dropout"])

    def forward(self, xs, xt, chunks=None, mask=None):
        hs, ht = self.s(xs), self.t(xt)
        g = self.gate(torch.cat((hs, ht), 1))
        hg = g * ht + (1 - g) * hs
        concat_path = self.w_o(torch.cat((hs, ht), 1))
        gated_path = self.lam * self.w_r(hg)
        self.last_gate = g.detach()
        self.last_path_norms = (concat_path.detach().norm(dim=1), gated_path.detach().norm(dim=1))
        return self.head(concat_path + gated_path)


class N2CrossAttention(nn.Module):
    """Single-head cross-attention: query = projected structured embedding, keys/values =
    projected frozen chunk embeddings; output added residually to the pooled text projection,
    then concatenated with the structured projection."""

    def __init__(self, n_s, n_t, p):
        super().__init__()
        d = p["fusion_dim"]
        self.s = nn.Sequential(nn.Linear(n_s, d), nn.ReLU())
        self.t = nn.Sequential(nn.Linear(n_t, d), nn.ReLU())
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(n_t, d, bias=False)
        self.v = nn.Linear(n_t, d, bias=False)
        self.attn_drop = nn.Dropout(p["dropout"])
        self.head = _Head(2 * d, p["hidden_dim"], p["dropout"])
        self.scale = 1.0 / math.sqrt(d)

    def forward(self, xs, xt, chunks, mask):
        hs, ht = self.s(xs), self.t(xt)
        chunks = chunks.float()
        scores = torch.einsum("bd,bld->bl", self.q(hs), self.k(chunks)) * self.scale
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        self.last_attn = attn.detach()
        context = torch.einsum("bl,bld->bd", self.attn_drop(attn), self.v(chunks))
        return self.head(torch.cat((hs, ht + context), 1))


ARCH = {"M4-LL": M4Gated, "N1": N1ResidualGated, "N2": N2CrossAttention}


def suggest(trial):
    # Same search space as 05 M4 (suggest_neural_params) for every architecture.
    return {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
        "fusion_dim": trial.suggest_categorical("fusion_dim", [32, 64, 128]),
    }


# ------------------------------------------------------------------ data
def load_chunks(cohort_ids, fold, max_chunks):
    path = TEXT_OUTER_ROOT / f"fold_{fold}" / "chunk" / "clinical_notes_chunk_embeddings.parquet"
    frame = pd.read_parquet(path, columns=["PATENCCSNID", "note_index", "note_source_row", "chunk_index", "chunk_features"])
    frame["PATENCCSNID"] = frame["PATENCCSNID"].astype(str)
    frame = frame.sort_values(["PATENCCSNID", "note_index", "note_source_row", "chunk_index"], kind="stable")
    position = {cid: i for i, cid in enumerate(cohort_ids)}
    chunks = np.zeros((len(cohort_ids), max_chunks, 768), dtype=np.float16)
    mask = np.zeros((len(cohort_ids), max_chunks), dtype=bool)
    truncated = 0
    for cid, group in frame.groupby("PATENCCSNID", sort=False):
        emb = np.stack(group["chunk_features"].to_numpy()).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-10)
        truncated += max(0, len(emb) - max_chunks)
        emb = emb[:max_chunks]
        chunks[position[cid], : len(emb)] = emb
        mask[position[cid], : len(emb)] = True
    assert mask.any(1).all(), "encounter without chunks"
    return torch.from_numpy(chunks).to(DEVICE), torch.from_numpy(mask).to(DEVICE), truncated


class FoldData:
    def __init__(self, structured, text, y, chunks=None, mask=None):
        self.structured, self.text, self.y = structured, text, y
        self.chunks, self.mask = chunks, mask

    def tensors(self, train_idx, eval_idx):
        imputer = SimpleImputer(strategy="median").fit(self.structured[train_idx])
        scaler = StandardScaler().fit(imputer.transform(self.structured[train_idx]))
        xs = scaler.transform(imputer.transform(self.structured)).astype(np.float32)
        xt = self.text / np.linalg.norm(self.text, axis=1, keepdims=True).clip(min=1e-10)

        def pack(idx):
            idx_t = torch.as_tensor(idx, device=DEVICE)
            return {
                "xs": torch.as_tensor(xs[idx], device=DEVICE),
                "xt": torch.as_tensor(xt[idx].astype(np.float32), device=DEVICE),
                "idx": idx_t,
                "y": torch.as_tensor(self.y[idx], device=DEVICE),
            }
        return pack(train_idx), pack(eval_idx)

    def batch_chunks(self, idx):
        if self.chunks is None:
            return None, None
        return self.chunks[idx], self.mask[idx]


@torch.no_grad()
def predict(model, data, packed, batch=128):
    model.eval()
    out = []
    for start in range(0, len(packed["y"]), batch):
        sl = slice(start, start + batch)
        chunks, mask = data.batch_chunks(packed["idx"][sl])
        out.append(torch.softmax(model(packed["xs"][sl], packed["xt"][sl], chunks, mask), 1))
    return torch.cat(out).cpu().numpy()


def train(arch, params, data, train_idx, eval_idx, epochs, seed, early_stop):
    set_seed(seed)
    tr, ev = data.tensors(train_idx, eval_idx)
    model = ARCH[arch](data.structured.shape[1], data.text.shape[1], params).to(DEVICE)
    counts = np.bincount(data.y[train_idx], minlength=4).clip(min=1)
    weights = torch.tensor(len(train_idx) / (4 * counts), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_state, best_score, best_epoch, stale = None, -np.inf, epochs, 0
    n, bs = len(train_idx), params["batch_size"]
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=generator).to(DEVICE)
        for start in range(0, n, bs):
            b = perm[start:start + bs]
            chunks, mask = data.batch_chunks(tr["idx"][b])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tr["xs"][b], tr["xt"][b], chunks, mask), tr["y"][b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if not early_stop:
            continue
        score = -mc_log_loss(data.y[eval_idx], predict(model, data, ev))
        if score > best_score + 1e-6:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= NCFG["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, predict(model, data, ev), best_epoch, ev


def n_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=list(ARCH), required=True)
    parser.add_argument("--n-trials", type=int, default=NCFG["n_trials"])
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--stability-seeds", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.backends.cudnn.benchmark = False

    cohort, structured, _ = load_cohort()
    ids, y = cohort["PATENCCSNID"].to_numpy(), cohort["class_id"].to_numpy()
    groups = cohort["PATID"].to_numpy()
    folds = outer_splits(cohort["outer_fold"].to_numpy())
    oof_rows, fold_rows, inner_rows = [], [], []

    for k in args.folds:
        t_fold = time.time()
        tr, te = folds[k]
        text = outer_text_embeddings(ids, k)
        chunks = mask = None
        truncated = 0
        if args.arch == "N2":
            chunks, mask, truncated = load_chunks(ids, k, NCFG["N2_max_chunks"])
        data = FoldData(structured, text, y, chunks, mask)
        splits = inner_splits(tr, y, groups, k)

        def objective(trial):
            params = suggest(trial)
            losses, epochs = [], []
            for j, (itr, iva) in enumerate(splits):
                _, prob, best_epoch, _ = train(args.arch, params, data, itr, iva, NCFG["max_epochs"], SEED + k * 100 + j, True)
                losses.append(mc_log_loss(y[iva], prob))
                epochs.append(best_epoch)
            trial.set_user_attr("best_epochs", epochs)
            trial.set_user_attr("inner_losses", losses)
            return -float(np.mean(losses))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + k))
        t_tune = time.time()
        study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
        tune_sec = time.time() - t_tune
        best = study.best_trial
        final_epochs = max(1, int(np.median(best.user_attrs["best_epochs"])))
        for t in study.trials:
            inner_rows.append({"arch": args.arch, "outer_fold": k, "trial": t.number, "inner_logloss": -t.value,
                               "best_epochs": json.dumps(t.user_attrs.get("best_epochs")), **t.params})

        seed_probs, extras = [], {}
        t_refit = time.time()
        for s in range(args.stability_seeds):
            seed = SEED + k + 1000 * s
            model, prob, _, ev = train(args.arch, best.params, data, tr, te, final_epochs, seed, False)
            seed_probs.append(prob)
            if s == 0:
                n_par = n_params(model)
                with torch.no_grad():
                    model.eval()
                    if args.arch in ("M4-LL", "N1"):
                        predict(model, data, ev, batch=len(te))
                        extras["mean_gate_text"] = float(model.last_gate.mean())
                    if args.arch == "N1":
                        cn, gn = model.last_path_norms
                        extras["lambda"] = float(model.lam)
                        extras["gated_to_concat_path_norm_ratio"] = float((gn / cn.clamp(min=1e-8)).mean())
                    if args.arch == "N2":
                        predict(model, data, ev, batch=len(te))
                        attn = model.last_attn
                        n_valid = data.mask[ev["idx"]].sum(1).float()
                        ent = -(attn.clamp(min=1e-12).log() * attn).sum(1)
                        extras["attn_entropy_norm"] = float((ent / n_valid.log().clamp(min=1e-8))[n_valid > 1].mean())
                        extras["attn_max_weight_mean"] = float(attn.max(1).values.mean())
            refit_sec = time.time() - t_refit if s == 0 else refit_sec
        prob = seed_probs[0]
        seed_metrics = [metric_values(y[te], p) for p in seed_probs]
        frame = cohort.iloc[te][["PATID", "PATENCCSNID", "outer_fold"]].copy()
        frame["model"], frame["true_class_id"], frame["predicted_class_id"] = args.arch, y[te], prob.argmax(1)
        frame[PROB_COLS] = prob
        oof_rows.append(frame)
        for s, p in enumerate(seed_probs[1:], start=1):
            extra = frame.copy()
            extra["model"] = f"{args.arch}_seed{s}"
            extra[PROB_COLS] = p
            extra["predicted_class_id"] = p.argmax(1)
            oof_rows.append(extra)
        fold_rows.append({
            "arch": args.arch, "outer_fold": k, "n_params": n_par,
            "best_inner_logloss": -best.value,
            "best_inner_logloss_per_fold": json.dumps([round(v, 4) for v in best.user_attrs["inner_losses"]]),
            "inner_best_epochs": json.dumps(best.user_attrs["best_epochs"]),
            "final_epochs": final_epochs, "params": json.dumps(best.params),
            "tune_sec": round(tune_sec, 1), "refit_sec_one_seed": round(refit_sec, 2),
            "fold_total_sec": round(time.time() - t_fold, 1),
            "n_chunks_truncated": truncated,
            "outer_test_AUROC_4c_seed0": seed_metrics[0]["AUROC_4c"],
            "outer_test_AUROC_4c_seed_sd": float(np.std([m["AUROC_4c"] for m in seed_metrics], ddof=1)) if len(seed_metrics) > 1 else np.nan,
            "outer_test_LogLoss_seed_sd": float(np.std([m["LogLoss"] for m in seed_metrics], ddof=1)) if len(seed_metrics) > 1 else np.nan,
            **extras,
        })
        print(json.dumps(fold_rows[-1]), flush=True)

    suffix = args.arch if args.folds == list(range(5)) else f"{args.arch}_folds{''.join(map(str, args.folds))}"
    pd.concat(oof_rows).to_csv(OUT / f"oof_predictions_{suffix}.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / f"fold_summary_{suffix}.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(OUT / f"optuna_trials_{suffix}.csv", index=False)
    write_json(OUT / f"run_summary_{suffix}.json", {
        "arch": args.arch, "device": str(DEVICE), "torch": torch.__version__, "n_trials": args.n_trials,
        "max_epochs": NCFG["max_epochs"], "patience": NCFG["patience"], "stability_seeds": args.stability_seeds,
        "primary_oof_seed_rule": "42 + outer_fold (seed index 0)",
        "total_sec": float(sum(r["fold_total_sec"] for r in fold_rows)),
    })


if __name__ == "__main__":
    main()
