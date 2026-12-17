r"""Block 5 — Anchor-encounter ICD-10 opioid identification (variant rule).

Output: data/processed/feature/structured/features_block5_icd.{parquet,csv}
Key:    PATENCCSNID  (one row per anchor encounter)
Source: HEAL_ground_truth.csv :: All_ICD_Codes (pipe-joined ICD-10 codes of
        the anchor encounter)

Variant rule
------------
Differs from the literal rule (OD ``^T40\.[0-4]X``, intentional
``^T40\.[0-4]X2``) only at the overdose layer:

    OUD          ^F11\.[12]
    Overdose     ^T40\.[0-4](X[1-4]|\d[1-4]|\dX)
                 5th char X or digit; intent (6th char) restricted to 1-4
    Intentional  ^T40\.[0-4](X2|\d2)
    Priority     intentional OD -> unintentional OD -> OUD without OD -> none

* Recovers digit-5th-position subcodes (e.g. T40.41 fentanyl, T40.42 tramadol).
* Drops intent 5 (adverse effect) and 6 (underdosing).
* Codes with no intent character (e.g. T40.21XA, T40.41XA) are counted as
  unintentional overdose — an assumption to state in the manuscript.
* Post hoc: defined after inspecting the observed codes.

Features (5)
------------
icd_oud                              any F11.1*/F11.2* code (independent of OD)
icd_class_non_related                \
icd_class_related_no_overdose         | one-hot of the four-class rule output
icd_class_overdose_unintentional      |
icd_class_overdose_intentional       /

Encounters absent from HEAL_ground_truth.csv get all-zero rows.
"""
import re

import pandas as pd

from .utils import GT_PATH, load_anchor, qc_features, save_block


OUD_RE         = re.compile(r"^F11\.[12]")
OVERDOSE_RE    = re.compile(r"^T40\.[0-4](X[1-4]|\d[1-4]|\dX)")
INTENTIONAL_RE = re.compile(r"^T40\.[0-4](X2|\d2)")

ICD_CLASSES = [
    "non_related",
    "related_no_overdose",
    "overdose_unintentional",
    "overdose_intentional",
]


def split_codes(all_icd_codes: str) -> list[str]:
    return [c.strip() for c in str(all_icd_codes).split("|") if c.strip()]


def classify_icd_variant(codes: list[str]) -> str:
    """Four-class label for one encounter's ICD-10 codes (variant rule)."""
    if any(INTENTIONAL_RE.match(c) for c in codes):
        return "overdose_intentional"
    if any(OVERDOSE_RE.match(c) for c in codes):
        return "overdose_unintentional"
    if any(OUD_RE.match(c) for c in codes):
        return "related_no_overdose"
    return "non_related"


def build_block5() -> pd.DataFrame:
    print("=== Block 5: Anchor-encounter ICD-10 opioid identification (variant) ===")
    anchor = load_anchor()
    gt = pd.read_csv(GT_PATH, usecols=["CSN", "All_ICD_Codes"]).rename(
        columns={"CSN": "PATENCCSNID"}
    )
    df = anchor[["PATENCCSNID"]].merge(gt, on="PATENCCSNID", how="left",
                                       validate="one_to_one")
    has_codes = df["All_ICD_Codes"].notna()
    print(f"  Anchor encounters with ICD codes: {int(has_codes.sum())} / {len(df)}")

    codes = df.loc[has_codes, "All_ICD_Codes"].map(split_codes)
    icd_class = pd.Series(pd.NA, index=df.index, dtype="object")
    icd_class.loc[has_codes] = codes.map(classify_icd_variant)

    out = pd.DataFrame({"PATENCCSNID": df["PATENCCSNID"]})
    out["icd_oud"] = 0
    out.loc[has_codes, "icd_oud"] = codes.map(
        lambda cs: int(any(OUD_RE.match(c) for c in cs))
    )
    for cls in ICD_CLASSES:
        out[f"icd_class_{cls}"] = icd_class.eq(cls).fillna(False).astype(int)

    print("  Four-class distribution:")
    print(icd_class.value_counts(dropna=False).to_string())

    qc_features(out, "Block 5 — ICD opioid identification (variant)")
    save_block(out, "features_block5_icd")
    return out
