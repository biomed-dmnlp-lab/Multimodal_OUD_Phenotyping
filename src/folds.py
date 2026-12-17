"""Patient-level nested fold manifest and the frozen data/folds.csv split.

1. build_fold_manifest(): StratifiedGroupKFold (seed 42) on the joint G0..G3
   label grouped by PATID; 5 outer folds, 4 inner folds per outer fold.
   Written to .../clinicalbert_task_adapted_multilabel/outer_cv/fold_manifest.csv
   (the ClinicalBERT outer-CV runners read it from there).
2. freeze_folds(): copies the outer_fold column to data/folds.csv together with
   y1..y4 and writes its SHA-256. Every experiment reads that one file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from oud_utils import MULTICLASS_ORDER, build_joint_folds, load_hierarchical_cohort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "feature" / "structured"
GT_PATH = PROJECT_ROOT / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv"
LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "ground truth" / "ground_truth_labels.parquet"
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
    / "clinicalbert_task_adapted_multilabel" / "outer_cv" / "fold_manifest.csv"
)
FOLDS_PATH = PROJECT_ROOT / "data" / "folds.csv"
FOLDS_SHA_PATH = PROJECT_ROOT / "data" / "folds.csv.sha256"


def build_fold_manifest(n_outer_folds: int = 5, n_inner_folds: int = 4, seed: int = 42) -> pd.DataFrame:
    cohort, _ = load_hierarchical_cohort(FEATURE_DIR, GT_PATH)
    manifest = cohort[["PATID", "PATENCCSNID", "group_id", "group"]].copy()

    outer_splits = build_joint_folds(
        manifest["group_id"].to_numpy(),
        manifest["PATID"].to_numpy(),
        n_folds=n_outer_folds,
        seed=seed,
    )
    manifest["outer_fold"] = -1
    for outer_fold, (_, heldout_indices) in enumerate(outer_splits):
        manifest.loc[heldout_indices, "outer_fold"] = outer_fold

    for outer_fold in range(n_outer_folds):
        column = f"inner_fold_outer_{outer_fold}"
        manifest[column] = -1
        outer_train = manifest[manifest["outer_fold"] != outer_fold]
        inner_splits = build_joint_folds(
            outer_train["group_id"].to_numpy(),
            outer_train["PATID"].to_numpy(),
            n_folds=n_inner_folds,
            seed=seed + outer_fold + 1,
        )
        for inner_fold, (_, validation_indices) in enumerate(inner_splits):
            manifest.loc[outer_train.index[validation_indices], column] = inner_fold

    validate_manifest(manifest, n_outer_folds, n_inner_folds)
    manifest["PATID"] = manifest["PATID"].astype(str)
    manifest["PATENCCSNID"] = manifest["PATENCCSNID"].astype(str)
    return manifest.sort_values(["outer_fold", "PATID", "PATENCCSNID"]).reset_index(drop=True)


def validate_manifest(manifest, n_outer_folds: int, n_inner_folds: int):
    if manifest["PATENCCSNID"].duplicated().any():
        raise ValueError("Manifest contains duplicate encounter IDs")
    if manifest.groupby("PATID")["outer_fold"].nunique().max() != 1:
        raise ValueError("A patient appears in more than one outer fold")
    if set(manifest["outer_fold"]) != set(range(n_outer_folds)):
        raise ValueError("Not every outer fold received encounters")

    for outer_fold in range(n_outer_folds):
        heldout = manifest["outer_fold"] == outer_fold
        column = f"inner_fold_outer_{outer_fold}"
        if not (manifest.loc[heldout, column] == -1).all():
            raise ValueError(f"Outer fold {outer_fold} has held-out rows assigned to an inner fold")
        if set(manifest.loc[~heldout, column]) != set(range(n_inner_folds)):
            raise ValueError(f"Outer fold {outer_fold} is missing an inner fold")
        if manifest.loc[~heldout].groupby("PATID")[column].nunique().max() != 1:
            raise ValueError(f"A patient crosses inner folds for outer fold {outer_fold}")
        if not (manifest.loc[heldout, "group_id"] == 3).any():
            raise ValueError(f"Outer fold {outer_fold} has no intentional-overdose encounter")


def write_fold_manifest(manifest: pd.DataFrame, output_file: Path = MANIFEST_PATH,
                        n_outer_folds: int = 5, n_inner_folds: int = 4, seed: int = 42) -> dict:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_file, index=False)
    summary = {
        "evaluation_scope": "outer_cv",
        "random_state": seed,
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_encounters": int(len(manifest)),
        "n_patients": int(manifest["PATID"].nunique()),
        "outer_fold_encounters": {
            str(key): int(value)
            for key, value in manifest["outer_fold"].value_counts().sort_index().items()
        },
        "outer_fold_g3": {
            str(key): int(value)
            for key, value in manifest.loc[manifest["group_id"] == 3, "outer_fold"]
            .value_counts().sort_index().items()
        },
        "manifest": str(output_file),
    }
    output_file.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


def freeze_folds(manifest_path: Path = MANIFEST_PATH) -> pd.DataFrame:
    """Write data/folds.csv (+ .sha256) from the manifest's outer_fold column."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Source manifest missing: {manifest_path}")

    manifest = pd.read_csv(manifest_path, dtype={"PATID": str, "PATENCCSNID": str})
    required = {"PATID", "PATENCCSNID", "outer_fold"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    cohort, _ = load_hierarchical_cohort(FEATURE_DIR, GT_PATH)
    cohort["PATID"] = cohort["PATID"].astype(str)
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)

    labels = (
        pd.read_parquet(LABELS_PATH)
        .rename(columns={"CSN": "PATENCCSNID"})[["PATENCCSNID", "multiclass_label"]]
        .copy()
    )
    labels["PATENCCSNID"] = labels["PATENCCSNID"].astype(str)
    unknown = set(labels["multiclass_label"]).difference(MULTICLASS_ORDER)
    if unknown:
        raise ValueError(f"Unknown multiclass labels: {sorted(unknown)}")
    class_to_id = {label: idx for idx, label in enumerate(MULTICLASS_ORDER)}
    labels["y4"] = labels["multiclass_label"].map(class_to_id).astype(int)

    merged = (
        cohort[["PATENCCSNID", "PATID", "Y1", "Y2", "Y3", "group_id"]]
        .rename(columns={"Y1": "y1", "Y2": "y2", "Y3": "y3"})
        .merge(labels[["PATENCCSNID", "y4"]], on="PATENCCSNID", validate="one_to_one")
        .merge(manifest[["PATENCCSNID", "outer_fold"]], on="PATENCCSNID", validate="one_to_one")
    )
    if len(merged) != len(cohort):
        raise ValueError(f"Row count mismatch after merge: cohort={len(cohort)}, merged={len(merged)}")

    # y2/y3 are NaN outside the eligible subset; that is intentional.
    merged = merged.sort_values("PATENCCSNID").reset_index(drop=True)

    n_encounters = len(merged)
    n_patients = merged["PATID"].nunique()
    if n_encounters != 721:
        raise ValueError(f"Expected 721 encounters, got {n_encounters}")
    if n_patients != 695:
        raise ValueError(f"Expected 695 patients, got {n_patients}")

    patient_fold_pairs = merged[["PATID", "outer_fold"]].drop_duplicates()
    if patient_fold_pairs["PATID"].duplicated().any():
        raise ValueError("Patients span multiple outer folds")

    # G3 has only 14 encounters; the frozen distribution is 1/5/3/3/2.
    per_fold_g3 = merged[merged["group_id"] == 3].groupby("outer_fold").size().to_dict()
    expected_g3 = {0: 1, 1: 5, 2: 3, 3: 3, 4: 2}
    if per_fold_g3 != expected_g3:
        raise ValueError(f"G3 per fold does not match expected {expected_g3}: got {per_fold_g3}")
    for fold in range(5):
        if set(merged.loc[merged["outer_fold"] == fold, "group_id"]) != {0, 1, 2, 3}:
            raise ValueError(f"fold_{fold} missing joint groups")

    out = merged[["PATENCCSNID", "PATID", "y1", "y2", "y3", "y4", "outer_fold"]]
    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FOLDS_PATH, index=False)
    digest = hashlib.sha256(FOLDS_PATH.read_bytes()).hexdigest()
    FOLDS_SHA_PATH.write_text(digest + "\n")
    print(f"wrote  {FOLDS_PATH}  ({len(out)} rows)")
    print(f"sha256 {digest}")
    return out
