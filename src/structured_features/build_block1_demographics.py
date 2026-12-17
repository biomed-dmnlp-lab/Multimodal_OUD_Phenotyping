"""Block 1 — Baseline demographics features.

Output: data/processed/feature/features_block1.{parquet,csv}
Key:    PATENCCSNID  (one row per encounter in the anchor)
"""

import numpy as np
import pandas as pd

from .utils import CLEAN_DIR, load_anchor, qc_features, save_block


def build_block1() -> pd.DataFrame:
    print("=== Block 1: Demographics ===")
    anchor = load_anchor()
    demo   = pd.read_csv(CLEAN_DIR / "demographics_clean.csv")
    demo["PATIENT_DOB"] = pd.to_datetime(demo["PATIENT_DOB"], errors="coerce")

    # Join anchor → demographics on PATID (left join; age computed per encounter)
    df = anchor[["PATID", "PATENCCSNID", "index_time"]].merge(
        demo[["PATID", "PATIENT_DOB", "gender_cat", "race_cat",
              "ethnicity_cat", "marital_cat"]],
        on="PATID",
        how="left",
    )

    # ── age_at_index ────────────────────────────────────────────────────────────
    df["age_at_index"] = (
        (df["index_time"] - df["PATIENT_DOB"]).dt.days / 365.25
    ).apply(np.floor).astype("Int64")  # nullable int to preserve NaN for missing DOB

    oob = (df["age_at_index"] < 18) | (df["age_at_index"] > 100)
    if oob.any():
        print(f"  [WARNING] {oob.sum()} row(s) with age outside [18, 100]")

    # ── Gender one-hot ──────────────────────────────────────────────────────────
    df["gender_female"]        = (df["gender_cat"] == "Female").astype(int)
    df["gender_male"]          = (df["gender_cat"] == "Male").astype(int)
    df["gender_other_unknown"] = (~df["gender_cat"].isin(["Female", "Male"])).astype(int)

    # ── Race one-hot ────────────────────────────────────────────────────────────
    for cat in ["race_white", "race_black", "race_asian", "race_other", "race_unknown"]:
        df[cat] = (df["race_cat"] == cat).astype(int)

    # ── Ethnicity one-hot ───────────────────────────────────────────────────────
    for cat in ["ethnicity_hispanic", "ethnicity_non_hispanic", "ethnicity_unknown"]:
        df[cat] = (df["ethnicity_cat"] == cat).astype(int)

    # ── Marital status one-hot ──────────────────────────────────────────────────
    for cat in [
        "marital_married", "marital_single", "marital_divorced_separated",
        "marital_widowed", "marital_unknown",
    ]:
        df[cat] = (df["marital_cat"] == cat).astype(int)

    # ── Output ──────────────────────────────────────────────────────────────────
    feature_cols = [
        "age_at_index",
        "gender_female", "gender_male", "gender_other_unknown",
        "race_white", "race_black", "race_asian", "race_other", "race_unknown",
        "ethnicity_hispanic", "ethnicity_non_hispanic", "ethnicity_unknown",
        "marital_married", "marital_single", "marital_divorced_separated",
        "marital_widowed", "marital_unknown",
    ]
    out = df[["PATENCCSNID"] + feature_cols].copy()

    qc_features(out, "Block 1 — Demographics")
    save_block(out, "features_block1")
    return out
