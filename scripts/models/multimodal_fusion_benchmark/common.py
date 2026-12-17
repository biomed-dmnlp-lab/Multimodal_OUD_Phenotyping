"""Shared paths, data loading, splits and metrics for the 09 fusion benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parents[2]
EXP_DIR = PROJECT_ROOT / "results" / "09_multimodal_fusion_benchmark"
LOG_DIR = PROJECT_ROOT / "logs" / "09_multimodal_fusion_benchmark"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from oud_utils import (  # noqa: E402
    FROZEN_FOLDS_SHA256,
    MULTICLASS_ORDER,
    align_outer_folds,
    load_multiclass_cohort,
)

RESULTS_DIR = EXP_DIR / "intermediate"  # raw pipeline outputs; curated outputs go to final/ and diagnostics/
FINAL_DIR = EXP_DIR / "final"
DIAG_DIR = EXP_DIR / "diagnostics"
ARTIFACT_DIR = PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
CONFIG = json.loads((PROJECT_ROOT / "config" / "multimodal_fusion_benchmark" / "benchmark_config.json").read_text())
OLD_RESULTS = PROJECT_ROOT / "results"
TEXT_OUTER_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
    / "clinicalbert_task_adapted_multiclass" / "outer_cv"
)
NESTED_ROOT = ARTIFACT_DIR / "nested_text_crossfit"
PROB_COLS = [f"prob_{label}" for label in MULTICLASS_ORDER]
N_CLASSES = len(MULTICLASS_ORDER)
SEED = int(CONFIG["random_state"])
N_INNER = int(CONFIG["n_inner_folds"])


def load_cohort():
    """721-row cohort in the exact row order used by 01/03/05 (inner splits depend on it)."""
    feature_dir = PROJECT_ROOT / "data" / "processed" / "feature" / "structured"
    labels_path = PROJECT_ROOT / "data" / "processed" / "ground truth" / "ground_truth_labels.parquet"
    cohort, feature_columns = load_multiclass_cohort(feature_dir, labels_path)
    cohort["PATID"] = cohort["PATID"].astype(str)
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    cohort["outer_fold"] = align_outer_folds(cohort["PATENCCSNID"], project_root=PROJECT_ROOT)
    heal = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv",
        usecols=["CSN", "Care_Type"], dtype={"CSN": str},
    ).drop_duplicates("CSN")
    cohort = cohort.merge(heal.rename(columns={"CSN": "PATENCCSNID"}), on="PATENCCSNID", how="left", validate="one_to_one")
    cohort["care_setting"] = cohort["Care_Type"].map({
        "Emergency Department": "ED",
        "Inpatient Medical": "Inpatient",
        "Inpatient Psychiatric": "Inpatient",
        "Outpatient": "Outpatient",
    }).fillna("Unknown")
    cohort["icd_opioid_positive"] = cohort["GT2_Diagnosis_Opioid_Related"].astype(int)
    structured = cohort[feature_columns].to_numpy(dtype=np.float32)
    return cohort, structured, feature_columns


def outer_splits(fold_ids):
    return [(np.where(fold_ids != k)[0], np.where(fold_ids == k)[0]) for k in range(5)]


def inner_splits(train_idx, target, groups, outer_fold):
    """Identical to the 01/03/05 tuning splits (StratifiedGroupKFold, seed 42 + outer fold)."""
    splitter = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + outer_fold)
    return [
        (train_idx[tr], train_idx[va])
        for tr, va in splitter.split(np.zeros(len(train_idx)), target[train_idx], groups[train_idx])
    ]


def load_text_embeddings(path: Path, cohort_ids, column="embedding_multiclass"):
    frame = pd.read_parquet(path)
    frame["PATENCCSNID"] = frame["PATENCCSNID"].astype(str)
    indexed = frame.set_index("PATENCCSNID")
    matrix = np.vstack(indexed.loc[cohort_ids, column].to_numpy()).astype(np.float32)
    assert matrix.shape == (len(cohort_ids), 768) and np.isfinite(matrix).all(), path
    return matrix


def outer_text_embeddings(cohort_ids, fold):
    return load_text_embeddings(
        TEXT_OUTER_ROOT / f"fold_{fold}" / "full_attention" / "encounter_embeddings_full_attention.parquet",
        cohort_ids,
    )


# ---------------------------------------------------------------- metrics
def _ovr_auroc(target, prob, classes):
    vals = []
    for c in classes:
        y = (target == c).astype(int)
        if 0 < y.sum() < len(y):
            vals.append(roc_auc_score(y, prob[:, c]))
        else:
            return np.nan
    return float(np.mean(vals))


def _ovr_auprc(target, prob, classes):
    vals = []
    for c in classes:
        y = (target == c).astype(int)
        if y.sum() == 0:
            return np.nan
        vals.append(average_precision_score(y, prob[:, c]))
    return float(np.mean(vals))


def mc_log_loss(target, prob):
    prob = np.clip(prob, 1e-15, 1.0)
    prob = prob / prob.sum(axis=1, keepdims=True)
    return float(log_loss(target, prob, labels=np.arange(N_CLASSES)))


ALL4 = list(range(N_CLASSES))
PHENO3 = [0, 1, 2]  # excludes overdose_intentional from the macro average only


def metric_values(target, prob):
    pred = prob.argmax(axis=1)
    return {
        "AUROC_4c": _ovr_auroc(target, prob, ALL4),
        "AUPRC_4c": _ovr_auprc(target, prob, ALL4),
        "BalAcc": balanced_accuracy_score(target, pred),
        "MacroF1": f1_score(target, pred, average="macro", labels=ALL4, zero_division=0),
        "Accuracy": accuracy_score(target, pred),
        "LogLoss": mc_log_loss(target, prob),
        "AUROC_3p": _ovr_auroc(target, prob, PHENO3),
        "AUPRC_3p": _ovr_auprc(target, prob, PHENO3),
    }


METRICS = ["AUROC_4c", "AUPRC_4c", "BalAcc", "MacroF1", "LogLoss", "AUROC_3p", "AUPRC_3p", "Accuracy"]


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
