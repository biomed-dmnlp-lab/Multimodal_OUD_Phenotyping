"""Nested (inner) cross-fit of the task-adapted ClinicalBERT text pipeline.

Why: in each outer fold the stage-1 encoder (and attention head) of 03 was trained on
~75% of the outer-training encounters, so their embeddings carry their own labels.
Inner-CV predictions on those encounters are therefore optimistic and cannot be used to
learn late-fusion weights. Here, for every outer fold k and inner fold j (the same
StratifiedGroupKFold splits used for tuning in 01/03/05), the full text pipeline
(stage-1 fine-tune -> chunk cache -> full_attention head) is re-run on
outer-train(k) minus inner-val(k, j). Both outer-test(k) and inner-val(k, j) are marked
"heldout" and are never used for gradients, checkpoint selection or early stopping.

The original scripts are reused unchanged via custom manifests (outer_fold=0 means heldout).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from common import CONFIG, NESTED_ROOT, PROJECT_ROOT, inner_splits, load_cohort, outer_splits

SCRIPT_DIR = PROJECT_ROOT / "scripts" / "models" / "note_clinicalbert_finetune"
ORIG_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
    / "clinicalbert_task_adapted_multilabel" / "outer_cv" / "fold_manifest.csv"
)


def run(cmd):
    env = dict(os.environ, **CONFIG.get("env", {}))
    print("\n$ " + shlex.join([str(c) for c in cmd]), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=PROJECT_ROOT, check=True, env=env)


def build_manifest(cohort, outer_fold, nested_val_ids, path):
    original = pd.read_csv(ORIG_MANIFEST, dtype={"PATID": str, "PATENCCSNID": str})
    original = original.set_index("PATENCCSNID").loc[cohort["PATENCCSNID"]].reset_index()
    excluded = (original["outer_fold"] == outer_fold) | original["PATENCCSNID"].isin(nested_val_ids)
    orig_inner = original[f"inner_fold_outer_{outer_fold}"]
    manifest = original[["PATID", "PATENCCSNID", "group_id", "group"]].copy()
    manifest["outer_fold"] = np.where(excluded, 0, 1)
    nested_inner = np.where(excluded, -1, np.where(orig_inner == 0, 0, 1))
    for k in range(5):
        manifest[f"inner_fold_outer_{k}"] = nested_inner
    # Sanity: patient-disjoint between heldout / early-stop / train.
    split = np.where(excluded, "heldout", np.where(nested_inner == 0, "es", "train"))
    assert pd.Series(split).groupby(manifest["PATID"].values).nunique().max() == 1
    manifest.to_csv(path, index=False)
    return pd.Series(split).value_counts().to_dict()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_lock(root):
    """Atomic per-pair lock so several workers can share one queue; stale locks are reclaimed."""
    lock = root / "worker.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                owner = int(lock.read_text().strip() or 0)
            except (ValueError, FileNotFoundError):
                owner = 0
            if owner and _pid_alive(owner):
                return None
            lock.unlink(missing_ok=True)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--inner-folds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--manifests-only", action="store_true")
    args = parser.parse_args()

    py = CONFIG.get("python") or sys.executable
    cfg = CONFIG["nested_text_crossfit"]
    cohort, _, _ = load_cohort()
    target = cohort["class_id"].to_numpy()
    groups = cohort["PATID"].to_numpy()
    folds = outer_splits(cohort["outer_fold"].to_numpy())
    legacy_state_path = NESTED_ROOT / "runner_state.json"
    legacy = json.loads(legacy_state_path.read_text()) if legacy_state_path.exists() else {}

    for k in args.outer_folds:
        train_idx, _ = folds[k]
        splits = inner_splits(train_idx, target, groups, k)
        for j in args.inner_folds:
            root = NESTED_ROOT / f"outer_{k}" / f"inner_{j}"
            root.mkdir(parents=True, exist_ok=True)
            pair_state_path = root / "pair_state.json"
            key = f"{k}_{j}"
            if not pair_state_path.exists() and legacy.get(key, {}).get("complete"):
                pair_state_path.write_text(json.dumps(legacy[key], indent=2))
            if pair_state_path.exists() and json.loads(pair_state_path.read_text()).get("complete"):
                continue
            lock = None if args.manifests_only else acquire_lock(root)
            if not args.manifests_only and lock is None:
                print(f"[outer {k} inner {j}] locked by another worker, skipping", flush=True)
                continue
            nested_val_ids = set(cohort["PATENCCSNID"].iloc[splits[j][1]])
            manifest = root / "nested_manifest.csv"
            counts = build_manifest(cohort, k, nested_val_ids, manifest)
            state = {key: {"split_counts": counts}}
            print(f"[outer {k} inner {j}] pid {os.getpid()} splits {counts}", flush=True)
            if args.manifests_only:
                continue
            t0 = time.time()
            if not (root / "stage1" / "run_summary.json").exists():
                s = cfg["stage1"]
                run([py, SCRIPT_DIR / "01_finetune_mean_mean.py",
                     "--outer-fold", 0, "--inner-fold", 0, "--fold-manifest", manifest,
                     "--output-dir", root / "stage1",
                     "--epochs", s["epochs"], "--batch-size", s["batch_size"], "--lr", s["lr"],
                     "--weight-decay", s["weight_decay"], "--dropout", s["dropout"],
                     "--chunk-batch-size", s["chunk_batch_size"],
                     "--max-notes-per-encounter", s["max_notes_per_encounter"],
                     "--max-chunks-per-note", s["max_chunks_per_note"],
                     "--precision", s["precision"], "--gradient-checkpointing",
                     "--skip-embedding-export"])
            t1 = time.time()
            if not (root / "chunk" / "cache_metadata.json").exists():
                c = cfg["cache"]
                cmd = [py, SCRIPT_DIR / "05_cache_task_adapted_chunks.py", "--task", "multiclass",
                       "--outer-fold", 0, "--inner-fold", 0, "--fold-manifest", manifest,
                       "--encoder-dir", root / "stage1" / "task_adapted_encoder",
                       "--output-dir", root / "chunk",
                       "--max-notes-per-encounter", cfg["stage1"]["max_notes_per_encounter"],
                       "--max-chunks-per-note", cfg["stage1"]["max_chunks_per_note"],
                       "--chunk-batch-size", c["chunk_batch_size"], "--precision", c["precision"]]
                if (root / "chunk" / "clinical_notes_chunk_embeddings.parquet").exists():
                    cmd.append("--overwrite")
                run(cmd)
            t2 = time.time()
            if not (root / "full_attention" / "run_summary.json").exists():
                a = cfg["attention"]
                run([py, SCRIPT_DIR / "06_train_external_attention_multilabel.py",
                     "--task", "multiclass", "--variant", a["variant"],
                     "--outer-fold", 0, "--inner-fold", 0, "--fold-manifest", manifest,
                     "--cache-file", root / "chunk" / "clinical_notes_chunk_embeddings.parquet",
                     "--output-root", root,
                     "--epochs", a["epochs"], "--patience", a["patience"],
                     "--batch-size", a["batch_size"], "--lr", a["lr"],
                     "--weight-decay", a["weight_decay"], "--hidden-dim", a["hidden_dim"],
                     "--dropout", a["dropout"], "--initial-gate", a["initial_gate"]])
            t3 = time.time()
            duplicate = root / "stage1" / "finetuned_model_mean_mean.pt"
            if duplicate.exists() and (root / "stage1" / "task_adapted_encoder").exists():
                duplicate.unlink()  # identical weights are kept in task_adapted_encoder/
            state[key].update({
                "stage1_sec": round(t1 - t0, 1), "cache_sec": round(t2 - t1, 1),
                "attention_sec": round(t3 - t2, 1), "complete": True, "worker_pid": os.getpid(),
            })
            pair_state_path.write_text(json.dumps(state[key], indent=2))
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
