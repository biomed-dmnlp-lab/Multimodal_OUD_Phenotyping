"""Block 3 — Diagnosis history features (v2).

Output: data/processed/feature/structured/features_block3.{parquet,csv}
Key:    PATENCCSNID  (one row per anchor encounter)

v2 changes vs v1
----------------
* Single "ever" lookback (full patient history) replaces 365d window.
* Removed principal_* (mostly opioid-suppressed, low coverage).
* Removed n_total_dx_365d (redundant with n_distinct_dx_codes).
* Removed days_since_* and has_prior_* (signal preserved by *_ever flag).
* Encounter-level OUD classification: the anchor encounter's own ICDs are
  legitimate inputs (no current-CSN exclusion, no time filter).

Opioid handling: opioid ICDs are kept as explicit features
(``dx_opioid_use_ever`` and ``n_opioid_dx_ever``).

Feature list (17)
-----------------
3.1  Category binaries (12)
     dx_{depression,anxiety,bipolar,psychotic,PTSD,
         alcohol_use,stimulant_use,cannabis_use,sedative_use,chronic_pain}_ever
     dx_opioid_use_ever (any opioid_related/overdose/withdrawal group)
     dx_other_SUD_ever  (any SUD group incl. opioid)
3.2  Burden counts (5)
     n_psych_dx_ever, n_SUD_dx_ever, n_opioid_dx_ever,
     n_pain_dx_ever, n_distinct_dx_codes_ever
"""

import pandas as pd

from .utils import CLEAN_DIR, load_anchor, patient_events, qc_features, save_block


PSYCH_GROUPS  = ["depression", "anxiety", "bipolar", "psychotic", "PTSD"]
OPIOID_GROUPS = ["opioid_related", "opioid_overdose", "opioid_withdrawal"]
SUD_GROUPS    = ["other_SUD", "alcohol_use", "cannabis_use",
                 "sedative_use", "stimulant_use"] + OPIOID_GROUPS
CATEGORY_GROUPS = [
    "depression", "anxiety", "bipolar", "psychotic", "PTSD",
    "alcohol_use", "stimulant_use", "cannabis_use", "sedative_use",
    "chronic_pain",
]


def _any_in_group(series: pd.Series, groups: list[str]) -> pd.Series:
    """True if diagnosis_group string contains any listed group."""
    pattern = "|".join(groups)
    return series.str.contains(pattern, case=False, na=False, regex=True)


def build_block3() -> pd.DataFrame:
    print("=== Block 3: Diagnosis History (v2) ===")
    anchor = load_anchor()
    dx_raw = pd.read_csv(CLEAN_DIR / "encounter_diagnoses_clean.csv")
    dx_raw["dx_date"]     = pd.to_datetime(dx_raw["dx_date"], errors="coerce")
    dx_raw["PATENCCSNID"] = pd.to_numeric(dx_raw["PATENCCSNID"], errors="coerce").astype("Int64")

    # No opioid mask, no current-encounter exclusion: this is encounter-level
    # OUD classification, so the anchor encounter's own ICDs are valid inputs.
    dx = dx_raw.copy()
    print(f"  Diagnosis rows: {len(dx):,} (opioid-related kept: {int(dx_raw['is_opioid_related'].fillna(False).sum()):,})")

    dx_events = dx[["PATID", "PATENCCSNID", "dx_date",
                    "DIAGNOSIS_CODE", "diagnosis_group"]]
    prior = patient_events(anchor, dx_events)
    print(f"  Patient dx rows (anchor + all history): {len(prior):,}")

    anchor_csn = anchor["PATENCCSNID"].values
    out = pd.DataFrame({"PATENCCSNID": anchor_csn}).set_index("PATENCCSNID")

    def fill0(s):
        return s.reindex(anchor_csn, fill_value=0)

    # ── 3.1  Category binaries ─────────────────────────────────────────────────
    if prior.empty:
        for grp in CATEGORY_GROUPS:
            out[f"dx_{grp}_ever"] = 0
        out["dx_opioid_use_ever"] = 0
        out["dx_other_SUD_ever"]  = 0
    else:
        dg = prior["diagnosis_group"]
        for grp in CATEGORY_GROUPS:
            match = prior[dg.str.contains(grp, case=False, na=False)]
            present = match.groupby("PATENCCSNID_anchor").size().gt(0).astype(int)
            out[f"dx_{grp}_ever"] = fill0(present)

        opioid_match = prior[_any_in_group(dg, OPIOID_GROUPS)]
        opioid_present = opioid_match.groupby("PATENCCSNID_anchor").size().gt(0).astype(int)
        out["dx_opioid_use_ever"] = fill0(opioid_present)

        sud_match = prior[_any_in_group(dg, SUD_GROUPS)]
        sud_present = sud_match.groupby("PATENCCSNID_anchor").size().gt(0).astype(int)
        out["dx_other_SUD_ever"] = fill0(sud_present)

    # ── 3.2  Burden counts ─────────────────────────────────────────────────────
    if prior.empty:
        out["n_psych_dx_ever"]          = 0
        out["n_SUD_dx_ever"]            = 0
        out["n_opioid_dx_ever"]         = 0
        out["n_pain_dx_ever"]           = 0
        out["n_distinct_dx_codes_ever"] = 0
    else:
        dg = prior["diagnosis_group"]
        psych  = prior[_any_in_group(dg, PSYCH_GROUPS)]
        sud    = prior[_any_in_group(dg, SUD_GROUPS)]
        opioid = prior[_any_in_group(dg, OPIOID_GROUPS)]
        pain   = prior[dg.str.contains("chronic_pain", case=False, na=False)]

        out["n_psych_dx_ever"]  = fill0(psych.groupby("PATENCCSNID_anchor").size())
        out["n_SUD_dx_ever"]    = fill0(sud.groupby("PATENCCSNID_anchor").size())
        out["n_opioid_dx_ever"] = fill0(opioid.groupby("PATENCCSNID_anchor").size())
        out["n_pain_dx_ever"]   = fill0(pain.groupby("PATENCCSNID_anchor").size())
        out["n_distinct_dx_codes_ever"] = fill0(
            prior.groupby("PATENCCSNID_anchor")["DIAGNOSIS_CODE"].nunique()
        )

    out = out.reset_index()
    qc_features(out, "Block 3 — Diagnoses (v2)")
    save_block(out, "features_block3")
    return out
