"""Text attribution of the note modality on the final L2 logit-stacking output.

Path explained, per outer fold k (all components are the exact ones behind the reported L2):
  note chunks --(fold-k task-adapted ClinicalBERT, cached bf16 CLS)--> chunk embeddings
  --(fold-k full_attention pooler)--> 768-d encounter embedding
  --(Notes XGB-03, refit seed 42+k; reproduces stored OOF)--> P_N
  --(z_N = log clip(P_N, 1e-6))--> L2: softmax(b + beta_S z_S + beta_N z_N)

Level A  chunk Owen values. Players = the encounter's chunks. A chunk coalition C is pooled
         with the full_attention pooler restricted to C; the empty coalition is the fold's note
         reference N0 (same reference as l2_modality_shapley_oof.csv). The structured input is
         averaged over present (z_S) and absent (S0) exactly as in the 2-player modality Shapley,
         so for every encounter and class sum_chunks phi = note_shapley (phi_N) of the L2 export.
         Also reported on the stacker-input scale (z_N, note log-probability; empty = N0):
         sum_chunks phi_logp = z_N - N0, and the L2 logit contribution is beta_N * phi_logp.
Level B  leave-one-segment-out occlusion inside the top chunks (by |chunk phi| for the L2
         predicted class), re-encoded with the fold encoder (bf16, as the cache). Delta =
         f(all segments) - f(segment removed), on the L2 probability (observed z_S) and on z_N.
Level C  lexicon concepts aggregated from level-B deltas.

Run (background):  see results/12_multiclass_l2_stacking_interpretability/README.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCH_CODE = PROJECT_ROOT / "scripts" / "models" / "multimodal_fusion_benchmark"
BENCH = PROJECT_ROOT / "results" / "09_multimodal_fusion_benchmark"
INTERP = PROJECT_ROOT / "results" / "12_multiclass_l2_stacking_interpretability"
sys.path.insert(0, str(BENCH_CODE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from base_models import fit_text, load_params  # noqa: E402
from common import MULTICLASS_ORDER, TEXT_OUTER_ROOT, load_cohort, outer_text_embeddings  # noqa: E402
from multiclass_fusion_explain import (  # noqa: E402
    antithetic_permutations,
    coalition_masks,
    concept_attribution,
    encode_texts,
    load_attention_pooler,
    load_chunk_text_fn,
    path_contributions,
    pool_encounter,
    split_segments,
    summarize_permutations,
)
from transformers import AutoModel, AutoTokenizer  # noqa: E402

K = len(MULTICLASS_ORDER)
CLIP = 1e-6
CHUNK_META = ["PATENCCSNID", "note_source_row", "note_index", "NOTE_TYPE2", "chunk_index", "num_chunks_total"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--n-perm", type=int, default=256, help="antithetic permutations per encounter")
    p.add_argument("--exact-max-chunks", type=int, default=6, help="enumerate all n! orders when n <= this")
    p.add_argument("--n-top-chunks", type=int, default=3)
    p.add_argument("--max-segment-words", type=int, default=30)
    p.add_argument("--encode-batch-size", type=int, default=32)
    p.add_argument("--row-batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-encounters-per-fold", type=int, default=0, help="smoke test only")
    p.add_argument("--out-dir", default=str(INTERP / "l2_note_text_attribution"))
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def l2_prob(theta, zs, zn):
    """theta = (b1, b2, b3, beta_S, beta_N); zs, zn broadcastable (..., K) -> (..., K)."""
    b = torch.tensor([0.0, *theta[:3]], dtype=torch.float64, device=zn.device)
    return torch.softmax(b + theta[3] * zs + theta[4] * zn, dim=-1)


class NoteHead:
    """Notes XGB-03 for one fold: pooled embedding (torch, cuda) -> class probability (float64)."""

    def __init__(self, model):
        self.booster = model.get_booster()
        self.booster.set_param({"device": "cpu", "nthread": 8})

    def __call__(self, emb: torch.Tensor) -> torch.Tensor:
        prob = self.booster.inplace_predict(emb.float().cpu().numpy())
        return torch.from_numpy(np.asarray(prob, dtype=np.float64)).to(emb.device)


def permutations_for(n, args, rng):
    if n <= args.exact_max_chunks:
        perms = np.asarray(list(itertools.permutations(range(n))))
        return perms, True
    return antithetic_permutations(n, args.n_perm, rng), False


@torch.no_grad()
def chunk_owen(pooler, head, chunks, note_pos, n_notes, perms, theta, zs, s0, n0, row_batch):
    """Returns phi_l2 (n x K), se_l2, phi_logp (n x K), se_logp, z_full (K)."""
    device = chunks.device
    n = chunks.shape[0]
    perms_t = torch.from_numpy(perms).to(device)
    masks = coalition_masks(perms_t)[:, 1:].reshape(-1, n)  # (M*n) x n, step 1..n
    zs_out = []
    for start in range(0, len(masks), row_batch):
        emb, _, _ = pool_encounter(pooler, chunks, note_pos, n_notes, masks[start:start + row_batch])
        zs_out.append(torch.log(head(emb).clamp(CLIP, 1.0)))
    z = torch.cat(zs_out).reshape(len(perms), n, K)
    z = torch.cat((n0.expand(len(perms), 1, K), z), dim=1)  # step 0 = reference N0
    present = l2_prob(theta, zs, z)
    absent = l2_prob(theta, s0, z)
    per_l2 = 0.5 * (path_contributions(present, perms_t) + path_contributions(absent, perms_t))
    per_logp = path_contributions(z, perms_t)
    phi_l2, se_l2 = summarize_permutations(per_l2)
    phi_logp, se_logp = summarize_permutations(per_logp)
    return phi_l2, se_l2, phi_logp, se_logp, z[0, -1]


def main():
    args = parse_args()
    out = Path(args.out_dir)
    (out / "_partial").mkdir(parents=True, exist_ok=True)
    (out / "phi_text").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device} args={vars(args)}")

    cohort, _, _ = load_cohort()
    ids = cohort["PATENCCSNID"].to_numpy()
    y = cohort["class_id"].to_numpy()
    folds = cohort["outer_fold"].to_numpy()
    spec = json.loads((INTERP / "l2_model_specification.json").read_text())
    master = pd.read_csv(INTERP / "l2_oof_predictions.csv", dtype={"PATENCCSNID": str, "PATID": str})
    master = master.set_index("PATENCCSNID")
    shap = pd.read_csv(INTERP / "l2_modality_shapley_oof.csv", dtype={"PATENCCSNID": str})
    phi_n_ref = shap.pivot(index="PATENCCSNID", columns="target_class_id", values="note_shapley")
    cols = lambda pfx: [f"{pfx}_class{j}_{c}" for j, c in enumerate(MULTICLASS_ORDER)]  # noqa: E731
    zs_all = master[cols("structured_logprob_input")]
    zn_all = master[cols("note_logprob_input")]
    pn_all = master[cols("note_prob")]
    l2_all = master[cols("l2_prob")]

    params = load_params("notes_xgb")
    chunk_text_fn = load_chunk_text_fn(PROJECT_ROOT)
    notes_text = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "clean" / "notes_cleaned.csv",
        usecols=["PATENCCSNID", "NOTE_FULL_TEXT_CLEAN"], dtype={"PATENCCSNID": str},
    )
    rng = np.random.default_rng(args.seed)
    t_start = time.time()

    for k in args.folds:
        part = out / "_partial" / f"fold_{k}.pkl"
        if part.exists() and not args.no_resume and not args.max_encounters_per_fold:
            log(f"fold {k}: found {part.name}, skipping (use --no-resume to recompute)")
            continue
        fold_rng = np.random.default_rng([args.seed, k])
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        fp = spec["fitted_parameters_by_fold"][str(k)]
        theta = [fp["intercepts"][c] for c in MULTICLASS_ORDER[1:]] + [fp["beta_struct"], fp["beta_text"]]
        s0 = torch.tensor([spec["shapley_reference"]["structured_reference_logprob_by_fold"][str(k)][c]
                           for c in MULTICLASS_ORDER], dtype=torch.float64, device=device)
        n0 = torch.tensor([spec["shapley_reference"]["note_reference_logprob_by_fold"][str(k)][c]
                           for c in MULTICLASS_ORDER], dtype=torch.float64, device=device)

        text = outer_text_embeddings(ids, k)
        model = fit_text(params[k], text[tr], y[tr], 42 + k)
        head = NoteHead(model)
        stored_pn = pn_all.loc[ids[te]].to_numpy()
        refit_pn = head(torch.from_numpy(text[te]).to(device)).cpu().numpy()
        refit_diff = float(np.abs(refit_pn - stored_pn).max())
        log(f"fold {k}: Notes XGB-03 refit max|dp| vs stored OOF = {refit_diff:.2e}")
        if refit_diff > 1e-5:
            raise RuntimeError(f"fold {k}: refit does not reproduce stored note OOF ({refit_diff})")

        pooler = load_attention_pooler(TEXT_OUTER_ROOT / f"fold_{k}" / "full_attention" / "model_full_attention.pt", device)
        cache_dir = TEXT_OUTER_ROOT / f"fold_{k}" / "chunk"
        cache_args = json.loads((cache_dir / "cache_metadata.json").read_text())["args"]
        chunks = pd.read_parquet(cache_dir / "clinical_notes_chunk_embeddings.parquet", filters=[("split", "==", "heldout")])
        chunks["PATENCCSNID"] = chunks["PATENCCSNID"].astype(str)
        chunks = chunks.sort_values(["PATENCCSNID", "note_index", "note_source_row", "chunk_index"], kind="stable")
        groups = dict(tuple(chunks.groupby("PATENCCSNID", sort=False)))
        stored_emb = pd.read_parquet(TEXT_OUTER_ROOT / f"fold_{k}" / "full_attention" / "encounter_embeddings_full_attention.parquet",
                                     columns=["PATENCCSNID", "embedding_multiclass"])
        stored_emb = stored_emb.assign(PATENCCSNID=stored_emb["PATENCCSNID"].astype(str)).set_index("PATENCCSNID")
        enc_dir = TEXT_OUTER_ROOT / f"fold_{k}" / "stage1" / "task_adapted_encoder"
        tokenizer = AutoTokenizer.from_pretrained(str(enc_dir), local_files_only=True)
        encoder = AutoModel.from_pretrained(str(enc_dir), local_files_only=True).to(device).eval()

        te_ids = ids[te][: args.max_encounters_per_fold] if args.max_encounters_per_fold else ids[te]
        chunk_frames, enc_rows, seg_jobs = [], [], []
        t_fold = time.time()
        for i, eid in enumerate(te_ids):
            g = groups[eid].reset_index(drop=True)
            n = len(g)
            note_codes, note_pos = np.unique(g["note_source_row"], return_inverse=True)
            note_pos_t = torch.from_numpy(note_pos).to(device)
            cm = torch.from_numpy(np.stack(g["chunk_features"].to_numpy()).astype(np.float32)).to(device)
            with torch.no_grad():
                emb_full, cw, nw = pool_encounter(pooler, cm, note_pos_t, len(note_codes),
                                                  torch.ones((1, n), dtype=torch.bool, device=device))
            pool_err = float(np.abs(emb_full[0].cpu().numpy() - np.asarray(stored_emb.loc[eid, "embedding_multiclass"], np.float32)).max())
            zs = torch.tensor(zs_all.loc[eid].to_numpy(), dtype=torch.float64, device=device)
            perms, exact = permutations_for(n, args, fold_rng)
            phi, se, phi_lp, se_lp, z_full = chunk_owen(pooler, head, cm, note_pos_t, len(note_codes), perms,
                                                        theta, zs, s0, n0, args.row_batch)
            phi, se, phi_lp, se_lp = (t.cpu().numpy() for t in (phi, se, phi_lp, se_lp))
            z_full_np = z_full.cpu().numpy()
            f_full = l2_prob(theta, zs, z_full).cpu().numpy()
            pred = int(l2_all.loc[eid].to_numpy().argmax())
            phi_n = phi_n_ref.loc[eid].to_numpy()

            meta = g[CHUNK_META].copy()
            meta.insert(1, "outer_fold", k)
            meta["n_chunks_encounter"] = n
            meta["chunk_attention_weight"] = cw[0].cpu().numpy()
            meta["note_attention_weight"] = nw[0].cpu().numpy()[note_pos]
            for j, c in enumerate(MULTICLASS_ORDER):
                meta[f"phi_l2_{c}"] = phi[:, j]
                meta[f"se_l2_{c}"] = se[:, j]
            for j, c in enumerate(MULTICLASS_ORDER):
                meta[f"phi_note_logprob_{c}"] = phi_lp[:, j]
            chunk_frames.append(meta)
            enc_rows.append({
                "PATENCCSNID": eid, "outer_fold": k, "n_chunks": n, "n_notes": len(note_codes),
                "exact_enumeration": exact, "n_permutations": len(perms),
                "true_class_id": int(y[np.where(ids == eid)[0][0]]), "l2_pred_class_id": pred,
                "pooling_max_abs_error_vs_stored_embedding": pool_err,
                "repooled_note_prob_max_abs_error_vs_stored": float(np.abs(np.exp(z_full_np) - pn_all.loc[eid].to_numpy()).max()),
                "repooled_note_logprob_max_abs_error": float(np.abs(z_full_np - zn_all.loc[eid].to_numpy()).max()),
                "repooled_l2_prob_max_abs_error": float(np.abs(f_full - l2_all.loc[eid].to_numpy()).max()),
                "max_abs_efficiency_error_l2": float(np.abs(phi.sum(0) - phi_n).max()),
                "max_abs_efficiency_error_logprob": float(np.abs(phi_lp.sum(0) - (z_full_np - n0.cpu().numpy())).max()),
                **{f"phi_N_{c}": phi_n[j] for j, c in enumerate(MULTICLASS_ORDER)},
                **{f"sum_chunk_phi_l2_{c}": phi[:, j].sum() for j, c in enumerate(MULTICLASS_ORDER)},
            })

            # Level B jobs: top chunks by |phi| for the L2 predicted class
            for pos in np.argsort(-np.abs(phi[:, pred]))[: args.n_top_chunks]:
                if phi[pos, pred] == 0:
                    continue
                row = g.iloc[pos]
                note = notes_text.iloc[int(row["note_source_row"])]
                if note["PATENCCSNID"] != eid:
                    raise ValueError(f"note_source_row mismatch for {eid}")
                pieces = chunk_text_fn(str(note["NOTE_FULL_TEXT_CLEAN"]), tokenizer,
                                       cache_args["max_length"], cache_args["overlap"])
                if len(pieces) != int(row["num_chunks_total"]):
                    raise ValueError(f"chunk reconstruction mismatch for {eid}")
                segs = split_segments(pieces[int(row["chunk_index"])], args.max_segment_words)
                if len(segs) < 2:
                    continue
                seg_jobs.append({
                    "eid": eid, "pos": int(pos), "segs": segs, "zs": zs, "pred": pred,
                    "texts": [" ".join(segs)] + [" ".join(segs[:j] + segs[j + 1:]) for j in range(len(segs))],
                    "cm": cm, "note_pos": note_pos_t, "n_notes": len(note_codes), "meta": row,
                    "chunk_phi_pred": float(phi[pos, pred]),
                    "z_full": z_full_np, "f_full": f_full,
                })
            if (i + 1) % 10 == 0 or i + 1 == len(te_ids):
                el = time.time() - t_fold
                log(f"fold {k}: chunk Owen {i + 1}/{len(te_ids)} encounters | {el / 60:.1f} min | "
                    f"ETA fold {el / (i + 1) * (len(te_ids) - i - 1) / 60:.1f} min")

        log(f"fold {k}: segment occlusion, {len(seg_jobs)} chunks, {sum(len(j['texts']) for j in seg_jobs)} texts")
        seg_rows = []
        if seg_jobs:
            flat = [t for j in seg_jobs for t in j["texts"]]
            encoded = encode_texts(flat, tokenizer, encoder, device, args.encode_batch_size)
            off = 0
            for job in seg_jobs:
                m = len(job["texts"])
                new = torch.from_numpy(encoded[off: off + m]).to(device)
                off += m
                batch = job["cm"].expand(m, -1, -1).clone()
                batch[:, job["pos"]] = new
                with torch.no_grad():
                    emb, _, _ = pool_encounter(pooler, batch, job["note_pos"], job["n_notes"],
                                               torch.ones(batch.shape[:2], dtype=torch.bool, device=device))
                    z = torch.log(head(emb).clamp(CLIP, 1.0))
                    f = l2_prob(theta, job["zs"], z).cpu().numpy()
                z = z.cpu().numpy()
                d_l2, d_lp = f[0] - f[1:], z[0] - z[1:]
                pos_e = np.where(ids == job["eid"])[0][0]
                for j, seg in enumerate(job["segs"]):
                    seg_rows.append({
                        "PATENCCSNID": job["eid"], "outer_fold": k,
                        "true_class": MULTICLASS_ORDER[y[pos_e]], "predicted_class": MULTICLASS_ORDER[job["pred"]],
                        "note_source_row": int(job["meta"]["note_source_row"]), "NOTE_TYPE2": job["meta"]["NOTE_TYPE2"],
                        "chunk_index": int(job["meta"]["chunk_index"]),
                        "chunk_phi_l2_predicted_class": job["chunk_phi_pred"],
                        "segment_index": j, "n_segments": len(job["segs"]), "segment_text": seg,
                        "reencoded_vs_cached_l2_prob_abs_diff": float(np.abs(f[0] - job["f_full"]).max()),
                        **{f"delta_{c}": float(d_l2[j, q]) for q, c in enumerate(MULTICLASS_ORDER)},
                        **{f"delta_note_logprob_{c}": float(d_lp[j, q]) for q, c in enumerate(MULTICLASS_ORDER)},
                    })
        pd.to_pickle({
            "chunks": pd.concat(chunk_frames, ignore_index=True), "encounters": pd.DataFrame(enc_rows),
            "segments": pd.DataFrame(seg_rows), "refit_max_abs_prob_diff": refit_diff,
        }, part if not args.max_encounters_per_fold else out / "_partial" / f"smoke_fold_{k}.pkl")
        del encoder, model
        torch.cuda.empty_cache()
        log(f"fold {k}: done in {(time.time() - t_fold) / 60:.1f} min (total {(time.time() - t_start) / 60:.1f} min)")

    if args.max_encounters_per_fold:
        log("smoke run finished; outputs not assembled")
        return
    assemble(out, args)


def assemble(out: Path, args):
    parts = [pd.read_pickle(out / "_partial" / f"fold_{k}.pkl") for k in range(5)]
    chunks = pd.concat([p["chunks"] for p in parts], ignore_index=True)
    enc = pd.concat([p["encounters"] for p in parts], ignore_index=True)
    segs = pd.concat([p["segments"] for p in parts], ignore_index=True)
    names = dict(enumerate(MULTICLASS_ORDER))
    enc.insert(enc.columns.get_loc("true_class_id") + 1, "true_class", enc["true_class_id"].map(names))
    enc.insert(enc.columns.get_loc("l2_pred_class_id") + 1, "l2_pred_class", enc["l2_pred_class_id"].map(names))

    info = enc.set_index("PATENCCSNID")[["true_class", "l2_pred_class"]]
    chunks = chunks.join(info, on="PATENCCSNID")
    pick = lambda frame, pfx, col: frame.apply(lambda r: r[f"{pfx}_{r[col]}"], axis=1)  # noqa: E731
    chunks["phi_l2_predicted_class"] = pick(chunks, "phi_l2", "l2_pred_class")
    chunks["phi_l2_true_class"] = pick(chunks, "phi_l2", "true_class")
    chunks["phi_note_logprob_predicted_class"] = pick(chunks, "phi_note_logprob", "l2_pred_class")
    chunks.to_csv(out / "l2_note_chunk_shapley.csv.gz", index=False)

    phi_cols = [c for c in chunks.columns if c.startswith(("phi_l2_", "phi_note_logprob_"))]
    notes = chunks.groupby(["PATENCCSNID", "outer_fold", "note_source_row", "note_index", "NOTE_TYPE2",
                            "true_class", "l2_pred_class"], sort=False).agg(
        n_chunks=("chunk_index", "size"), note_attention_weight=("note_attention_weight", "first"),
        **{c: (c, "sum") for c in phi_cols}).reset_index()
    notes.to_csv(out / "l2_note_note_shapley.csv", index=False)

    top = chunks.loc[chunks.groupby("PATENCCSNID")["phi_l2_predicted_class"].idxmax(),
                     ["PATENCCSNID", "NOTE_TYPE2", "phi_l2_predicted_class"]]
    enc = enc.merge(top.rename(columns={"NOTE_TYPE2": "top_chunk_note_type",
                                        "phi_l2_predicted_class": "top_chunk_phi_l2_predicted_class"}),
                    on="PATENCCSNID", how="left")
    enc.to_csv(out / "l2_note_encounter_summary.csv", index=False)

    by_type = []
    for scope, frame in (("all_encounters", notes),):
        frame = frame.assign(phi_pred=pick(frame, "phi_l2", "l2_pred_class"))
        for (cls, ntype), sub in frame.groupby(["l2_pred_class", "NOTE_TYPE2"]):
            by_type.append({"l2_pred_class": cls, "NOTE_TYPE2": ntype, "n_notes": len(sub),
                            "n_encounters": sub["PATENCCSNID"].nunique(),
                            "mean_phi_l2_predicted_class": sub["phi_pred"].mean(),
                            "mean_abs_phi_l2_predicted_class": sub["phi_pred"].abs().mean(),
                            "sum_phi_l2_predicted_class": sub["phi_pred"].sum()})
    pd.DataFrame(by_type).to_csv(out / "l2_note_type_summary.csv", index=False)

    segs.to_csv(out / "phi_text" / "l2_note_segment_occlusion.csv", index=False)
    concept_attribution(segs).to_csv(out / "l2_note_concept_attribution.csv", index=False)
    lp = segs.rename(columns={f"delta_{c}": f"_l2_{c}" for c in MULTICLASS_ORDER}).rename(
        columns={f"delta_note_logprob_{c}": f"delta_{c}" for c in MULTICLASS_ORDER})
    concept_attribution(lp).to_csv(out / "l2_note_concept_attribution_note_logprob.csv", index=False)

    checks = {
        "n_encounters": int(len(enc)), "n_unique_encounters": int(enc["PATENCCSNID"].nunique()),
        "n_chunks": int(len(chunks)), "n_segments": int(len(segs)),
        "n_encounters_exact_enumeration": int(enc["exact_enumeration"].sum()),
        "notes_xgb_refit_max_abs_prob_diff_by_fold": {k: p["refit_max_abs_prob_diff"] for k, p in enumerate(parts)},
        "max_pooling_error_vs_stored_embedding": float(enc["pooling_max_abs_error_vs_stored_embedding"].max()),
        "max_repooled_note_logprob_error": float(enc["repooled_note_logprob_max_abs_error"].max()),
        "n_encounters_repooled_note_logprob_error_gt_1e-4": int((enc["repooled_note_logprob_max_abs_error"] > 1e-4).sum()),
        "max_repooled_l2_prob_error": float(enc["repooled_l2_prob_max_abs_error"].max()),
        "max_efficiency_error_l2_sum_chunks_vs_phi_N": float(enc["max_abs_efficiency_error_l2"].max()),
        "max_efficiency_error_logprob": float(enc["max_abs_efficiency_error_logprob"].max()),
        "max_reencoded_vs_cached_l2_prob_diff": float(segs["reencoded_vs_cached_l2_prob_abs_diff"].max()) if len(segs) else None,
        "median_reencoded_vs_cached_l2_prob_diff": float(segs["reencoded_vs_cached_l2_prob_abs_diff"].median()) if len(segs) else None,
    }
    summary = {
        "model_explained": "final L2 logit stacking (09 benchmark), note pathway: chunks -> fold encoder -> full_attention pooler -> Notes XGB-03 -> log clip -> L2",
        "args": vars(args), "class_order": MULTICLASS_ORDER, "validation": checks,
        "phi_text_warning": "phi_text/ contains raw clinical note segments (PHI).",
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(json.dumps(checks, indent=1, default=str))
    log(f"assembled outputs in {out}")


if __name__ == "__main__":
    main()
