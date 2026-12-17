"""Build the fixed patient-level outer/inner fold manifest for ClinicalBERT (see src/folds.py)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from folds import MANIFEST_PATH, build_fold_manifest, write_fold_manifest  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build fixed nested patient-level folds for ClinicalBERT evaluation",
    )
    parser.add_argument("--n-outer-folds", type=int, default=5)
    parser.add_argument("--n-inner-folds", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-file", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n_outer_folds < 2 or args.n_inner_folds < 2:
        raise ValueError("n_outer_folds and n_inner_folds must both be at least 2")
    output_file = (
        Path(args.output_file).expanduser().resolve() if args.output_file else MANIFEST_PATH
    )
    if output_file.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_file}")

    manifest = build_fold_manifest(args.n_outer_folds, args.n_inner_folds, args.random_state)
    summary = write_fold_manifest(
        manifest, output_file, args.n_outer_folds, args.n_inner_folds, args.random_state,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
