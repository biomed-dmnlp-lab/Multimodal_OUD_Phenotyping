"""Run the leakage-free five-fold ClinicalBERT outer-CV pipeline."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
OUTER_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
    / "clinicalbert_task_adapted_multilabel" / "outer_cv"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run resumable five-fold ClinicalBERT outer CV")
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--inner-fold", type=int, default=0)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--attention-epochs", type=int, default=30)
    parser.add_argument("--attention-patience", type=int, default=5)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def run(command, dry_run: bool):
    print(f"\n$ {shlex.join([str(part) for part in command])}", flush=True)
    if not dry_run:
        subprocess.run([str(part) for part in command], cwd=PROJECT_ROOT, check=True)


def complete(path: Path, force: bool):
    return path.exists() and not force


def main():
    args = parse_args()
    if not args.folds or any(fold not in range(5) for fold in args.folds):
        raise ValueError("--folds must contain values in [0, 5)")
    folds = sorted(set(args.folds))
    python = Path(sys.executable).resolve()
    manifest = OUTER_ROOT / "fold_manifest.csv"

    if not complete(manifest, args.force):
        run([
            python, SCRIPT_DIR / "00_build_outer_fold_manifest.py", "--overwrite",
        ], args.dry_run)

    state = {"folds": folds, "inner_fold": args.inner_fold, "completed": {}}
    for fold in folds:
        fold_root = OUTER_ROOT / f"fold_{fold}"
        state["completed"][str(fold)] = {}

        stage1_summary = fold_root / "stage1" / "run_summary.json"
        if not complete(stage1_summary, args.force):
            run([
                python, SCRIPT_DIR / "03_finetune_mean_mean_multilabel.py",
                "--outer-fold", fold,
                "--inner-fold", args.inner_fold,
                "--fold-manifest", manifest,
                "--epochs", args.stage1_epochs,
                "--batch-size", 1,
                "--lr", "1e-5",
                "--weight-decay", "1e-4",
                "--dropout", "0.2",
                "--chunk-batch-size", 2,
                "--max-notes-per-encounter", 16,
                "--max-chunks-per-note", 16,
                "--precision", "bf16",
                "--gradient-checkpointing",
                "--skip-embedding-export",
            ], args.dry_run)
        state["completed"][str(fold)]["stage1"] = stage1_summary.exists()

        cache_summary = fold_root / "chunk" / "cache_metadata.json"
        if not complete(cache_summary, args.force):
            cache_command = [
                python, SCRIPT_DIR / "05_cache_task_adapted_chunks.py",
                "--outer-fold", fold,
                "--inner-fold", args.inner_fold,
                "--fold-manifest", manifest,
                "--max-notes-per-encounter", 16,
                "--max-chunks-per-note", 16,
                "--chunk-batch-size", 16,
                "--precision", "bf16",
            ]
            cache_file = fold_root / "chunk" / "clinical_notes_chunk_embeddings.parquet"
            if args.force or cache_file.exists():
                cache_command.append("--overwrite")
            run(cache_command, args.dry_run)
        state["completed"][str(fold)]["cache"] = cache_summary.exists()

        for variant in ("mean_mean", "full_attention"):
            attention_summary = fold_root / variant / "run_summary.json"
            if not complete(attention_summary, args.force):
                run([
                    python, SCRIPT_DIR / "06_train_external_attention_multilabel.py",
                    "--variant", variant,
                    "--outer-fold", fold,
                    "--inner-fold", args.inner_fold,
                    "--fold-manifest", manifest,
                    "--epochs", args.attention_epochs,
                    "--patience", args.attention_patience,
                    "--batch-size", 16,
                    "--lr", "1e-4",
                    "--weight-decay", "1e-4",
                    "--hidden-dim", 128,
                    "--dropout", "0.2",
                    "--initial-gate", "0.05",
                ], args.dry_run)
            state["completed"][str(fold)][variant] = attention_summary.exists()

        if not args.dry_run:
            (OUTER_ROOT / "runner_state.json").write_text(json.dumps(state, indent=2))

    all_folds_requested = folds == list(range(5))
    if all_folds_requested and not args.skip_evaluation:
        run([
            python, SCRIPT_DIR / "07_evaluate_outer_cv.py",
            "--outer-root", OUTER_ROOT,
            "--bootstrap-n", args.bootstrap_n,
            "--xgb-device", args.xgb_device,
        ], args.dry_run)
    elif not args.skip_evaluation:
        print("Skipping pooled evaluation because this run does not include all five folds.")


if __name__ == "__main__":
    main()