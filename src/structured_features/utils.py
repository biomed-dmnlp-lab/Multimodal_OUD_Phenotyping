"""Shared utilities for structured EHR feature engineering (RID456).

Path layout: src/structured_features/utils.py -> PROJECT_ROOT = parents[2].
"""
from pathlib import Path

import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR    = PROJECT_ROOT / "data" / "processed" / "clean"
FEAT_DIR     = PROJECT_ROOT / "data" / "processed" / "feature" / "structured"
GT_PATH      = PROJECT_ROOT / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv"


# ── I/O helpers ────────────────────────────────────────────────────────────────
def load_anchor() -> pd.DataFrame:
    """Load encounter_index_time.csv with index_time as datetime."""
    df = pd.read_csv(CLEAN_DIR / "encounter_index_time.csv")
    df["index_time"] = pd.to_datetime(df["index_time"])
    return df


def save_block(df: pd.DataFrame, name: str, out_dir: Path | None = None) -> None:
    """Save DataFrame as both .parquet and .csv to the feature output directory."""
    if out_dir is None:
        out_dir = FEAT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"{name}.parquet", index=False)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"  [saved] {name}  ({df.shape[0]} rows × {df.shape[1]} cols)")


# ── QC helper ──────────────────────────────────────────────────────────────────
def qc_features(df: pd.DataFrame, label: str) -> None:
    """Print NaN rates; flag columns >5% NaN (days_since_* are excluded from flag)."""
    print(f"\n--- QC: {label} ---")
    nan_pct = df.isnull().mean().mul(100).round(1)
    flagged = nan_pct[
        (nan_pct > 5) &
        ~nan_pct.index.str.startswith("days_since")
    ]
    if flagged.empty:
        print("  OK — no unexpected high-NaN columns")
    else:
        print("  WARNING — high NaN (>5%):")
        for col, pct in flagged.items():
            print(f"    {col}: {pct:.1f}%")


# ── Patient-event join helpers ────────────────────────────────────────────────
def patient_events(
    anchor: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    PATID self-join: return all event rows for the anchor's PATID.

    No time filter and no current-encounter exclusion — events from the
    anchor encounter itself and from prior/later encounters are all kept.
    Used for encounter-level classification where the task is to identify
    whether the anchor encounter is opioid-related, given everything in
    the patient record.

    Output columns: PATID, PATENCCSNID_anchor, index_time, PATENCCSNID_hist
    (if applicable), plus all other event columns.
    """
    anchor_slim = anchor[["PATID", "PATENCCSNID", "index_time"]].rename(
        columns={"PATENCCSNID": "PATENCCSNID_anchor"}
    )
    ev = events.copy()
    if "PATENCCSNID" in ev.columns:
        ev = ev.rename(columns={"PATENCCSNID": "PATENCCSNID_hist"})
    return anchor_slim.merge(ev, on="PATID", how="left")


def patient_events_window(
    anchor: pd.DataFrame,
    events: pd.DataFrame,
    time_col: str,
    days_back: int,
) -> pd.DataFrame:
    """All patient events with ``event_time >= index_time - days_back`` (no upper bound)."""
    pe = patient_events(anchor, events)
    if pe.empty or days_back is None:
        return pe
    return pe[
        pe[time_col] >= pe["index_time"] - pd.Timedelta(days=days_back)
    ].copy()
