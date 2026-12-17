"""Shared helpers for the OUD structured baselines (notebooks 01 & 02).

Only the truly common pieces live here so both notebooks use identical
splits and the same feature-importance definition:
    - load_hierarchical_cohort()  — 721-row cohort with joint hierarchical labels
    - build_joint_folds()         — 5-fold StratifiedGroupKFold on joint 4-group
      (legacy, kept only for the archived notebooks; new runners MUST use
      load_frozen_folds())
    - load_frozen_folds()         — read data/folds.csv (D1: single frozen split)
    - xgb_shap_values()           — native XGBoost TreeSHAP (N × F)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ── Joint hierarchical group codes (ordered by severity) ─────────────────────
GROUP_ORDER = ['G0_not_related', 'G1_related_no_OD',
               'G2_OD_unintentional', 'G3_OD_intentional']
GROUP_SHORT = ['G0 not-related', 'G1 related, no OD',
               'G2 OD unintentional', 'G3 OD intentional']

MULTICLASS_ORDER = [
    'non_related',
    'related_no_overdose',
    'overdose_unintentional',
    'overdose_intentional',
]
MULTICLASS_SHORT = [
    'Not related',
    'Related, no overdose',
    'Overdose, unintentional',
    'Overdose, intentional',
]


def load_multiclass_cohort(feat_dir: Path, labels_path: Path):
    """Load the analysis cohort with one mutually exclusive four-class target."""
    features = pd.read_parquet(feat_dir / 'X_structured_encounter_analysis.parquet')
    metadata = pd.read_parquet(feat_dir / 'encounter_metadata_analysis.parquet')
    labels = pd.read_parquet(labels_path).rename(columns={'CSN': 'PATENCCSNID'})
    required = {'PATENCCSNID', 'multiclass_label'}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f'Ground truth is missing columns: {sorted(missing)}')
    if labels['PATENCCSNID'].duplicated().any():
        raise ValueError('Ground truth contains duplicate encounter IDs')

    cohort = (
        metadata.merge(features, on='PATENCCSNID', validate='one_to_one')
        .merge(
            labels[['PATENCCSNID', 'multiclass_label']],
            on='PATENCCSNID',
            how='left',
            validate='one_to_one',
        )
    )
    if cohort['multiclass_label'].isna().any():
        missing_ids = cohort.loc[
            cohort['multiclass_label'].isna(), 'PATENCCSNID'
        ].tolist()
        raise ValueError(f'Analysis encounters lack flat labels: {missing_ids[:5]}')
    unknown = set(cohort['multiclass_label']).difference(MULTICLASS_ORDER)
    if unknown:
        raise ValueError(f'Unknown multiclass labels: {sorted(unknown)}')

    class_to_id = {label: index for index, label in enumerate(MULTICLASS_ORDER)}
    cohort['class_id'] = cohort['multiclass_label'].map(class_to_id).astype(int)
    feature_columns = [column for column in features.columns if column != 'PATENCCSNID']
    return cohort, feature_columns


def load_hierarchical_cohort(feat_dir: Path, gt_path: Path):
    """Load the 721-row analysis cohort with hierarchical labels.

    Returns
    -------
    df : DataFrame with PATENCCSNID, PATID, index_time, all 74 feature columns,
         Y1 / Y2 / Y3 (Y2/Y3 = NaN where the parent label is 0), group_id
         (0..3 following GROUP_ORDER), and group (short string).
    feat_cols : list of the 74 structured feature column names.
    """
    X_all = pd.read_parquet(feat_dir / 'X_structured_encounter_analysis.parquet')
    meta  = pd.read_parquet(feat_dir / 'encounter_metadata_analysis.parquet')
    gt    = pd.read_csv(gt_path).rename(columns={'CSN': 'PATENCCSNID'})
    gt    = gt[['PATENCCSNID', 'GT1_Text_Opioid_Related',
                'GT1_Text_Opioid_Overdose', 'GT1_Text_Opioid_Intentionality']]

    df = (meta.merge(X_all, on='PATENCCSNID')
              .merge(gt, on='PATENCCSNID', how='left', validate='one_to_one'))

    df['Y1'] = (df['GT1_Text_Opioid_Related'] == 'Yes').astype(int)
    df['Y2'] = df['GT1_Text_Opioid_Overdose'].map({'Yes': 1, 'No': 0})
    df['Y3'] = df['GT1_Text_Opioid_Intentionality'].map({
        'Intentional/likely intentional':     1,
        'Unintentional/likely unintentional': 0,
    })

    def _grp(r):
        if r.Y1 == 0: return 0
        if r.Y2 == 0: return 1
        if r.Y3 == 0: return 2
        return 3
    df['group_id'] = df.apply(_grp, axis=1)
    df['group']    = df['group_id'].map(dict(enumerate(GROUP_ORDER)))

    feat_cols = [c for c in X_all.columns if c != 'PATENCCSNID']
    return df, feat_cols


def build_joint_folds(group_id: np.ndarray, groups: np.ndarray,
                      n_folds: int = 5, seed: int = 42):
    """5-fold StratifiedGroupKFold on the joint 4-group label.

    DEPRECATED for new experiments. Kept only so the archived notebook 02
    and legacy checkpoints stay reproducible. New pipelines MUST call
    load_frozen_folds() so every experiment reads the single frozen split
    committed to data/folds.csv (see doc D1).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(group_id)), group_id, groups))


FROZEN_FOLDS_REL_PATH = "data/folds.csv"
FROZEN_FOLDS_SHA256 = (
    "d937dabac45964fe1fddeb67d730658fb56e61bde2afb11e49244f80d7a3ef30"
)
_FROZEN_FOLDS_COLUMNS = ("PATENCCSNID", "PATID", "y1", "y2", "y3", "y4", "outer_fold")


def _project_root_from(start: Path | None) -> Path:
    if start is None:
        start = Path(__file__).resolve().parent.parent
    start = Path(start).resolve()
    if (start / FROZEN_FOLDS_REL_PATH).exists():
        return start
    for parent in start.parents:
        if (parent / FROZEN_FOLDS_REL_PATH).exists():
            return parent
    raise FileNotFoundError(
        f"Could not locate {FROZEN_FOLDS_REL_PATH} from {start}"
    )


def load_frozen_folds(
    project_root: Path | None = None,
    verify_sha: bool = True,
) -> pd.DataFrame:
    """Return the canonical frozen split (D1) as a DataFrame.

    Columns: PATENCCSNID, PATID, y1, y2, y3, y4, outer_fold. y2/y3 are NaN
    outside their eligible subsets by construction. Set verify_sha=False only
    when intentionally regenerating the split; every runner should keep the
    check on and record FROZEN_FOLDS_SHA256 in its run_summary.json.
    """
    root = _project_root_from(project_root)
    path = root / FROZEN_FOLDS_REL_PATH
    if not path.exists():
        raise FileNotFoundError(f"Frozen folds file missing: {path}")
    if verify_sha:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != FROZEN_FOLDS_SHA256:
            raise RuntimeError(
                f"data/folds.csv SHA-256 mismatch (got {digest}, expected "
                f"{FROZEN_FOLDS_SHA256}). If you regenerated the split, update "
                "FROZEN_FOLDS_SHA256 in src/oud_utils.py and every archived run."
            )
    frame = pd.read_csv(path, dtype={"PATID": str, "PATENCCSNID": str})
    missing = set(_FROZEN_FOLDS_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame["PATENCCSNID"].duplicated().any():
        raise ValueError(f"{path} contains duplicate PATENCCSNID")
    return frame[list(_FROZEN_FOLDS_COLUMNS)].copy()


def align_outer_folds(
    encounter_ids: np.ndarray | pd.Series,
    project_root: Path | None = None,
    verify_sha: bool = True,
) -> np.ndarray:
    """Return outer_fold ids aligned positionally to encounter_ids."""
    frame = load_frozen_folds(project_root, verify_sha=verify_sha)
    lookup = frame.set_index("PATENCCSNID")["outer_fold"]
    encounter_ids = pd.Series(encounter_ids).astype(str)
    missing = set(encounter_ids).difference(lookup.index)
    if missing:
        raise ValueError(
            f"{len(missing)} encounters not present in data/folds.csv: "
            f"{sorted(missing)[:5]}"
        )
    return lookup.reindex(encounter_ids).to_numpy(dtype=int)


def xgb_shap_values(xgb_model, X: np.ndarray) -> np.ndarray:
    """Per-sample TreeSHAP values for an XGBClassifier (N × F).

    Uses XGBoost's native `pred_contribs=True` — this is TreeSHAP by
    construction and avoids the `shap` package incompatibility with
    XGBoost ≥ 3.2. The bias column returned by XGBoost is dropped.
    """
    import xgboost as xgb
    booster  = xgb_model.get_booster()
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    return contribs[:, :-1]
