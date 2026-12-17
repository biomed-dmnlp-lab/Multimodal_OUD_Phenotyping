"""Block 4 — Medication features (v2).

Produces two output files:

  features_block4_cm.{parquet,csv}   — Block 4.1: Current Medications  (9 features)
  features_block4_mar.{parquet,csv}  — Block 4.2: Medication Admin (MAR) (10 features)

Key: PATENCCSNID (one row per anchor encounter)

v2 changes vs v1
----------------
* All multi-window features collapsed to a single "ever" lookback.
* For MAR, ONE recent window retained (`mar_any_opioid_30d`) because MAR is
  minute-precision and recency carries distinct signal.
* Removed days_since_* and has_prior_* (signal preserved by *_ever flags).
* Encounter-level OUD classification: the anchor encounter's own meds are
  legitimate inputs (no current-CSN exclusion, no time filter).

Block 4.1 notes
---------------
* Timestamp: med_date (encounter-level precision; known limitation).
* Filter: med_date_source != 'UNANCHORED'.

Block 4.2 notes
---------------
* Timestamp: admin_time (minute-level precision).
* Filter: is_true_admin == True.
"""

import pandas as pd

from .utils import (
    CLEAN_DIR,
    load_anchor,
    patient_events,
    patient_events_window,
    qc_features,
    save_block,
)


# ─────────────────────────────────────────────────────────────────────────────
# Block 4.1 — Current Medications (CM)
# ─────────────────────────────────────────────────────────────────────────────
def build_block4_cm() -> pd.DataFrame:
    print("=== Block 4.1: Current Medications (v2) ===")
    anchor = load_anchor()
    cm = pd.read_csv(CLEAN_DIR / "current_meds_clean.csv")
    cm["med_date"]    = pd.to_datetime(cm["med_date"], errors="coerce")
    cm["PATENCCSNID"] = pd.to_numeric(cm["PATENCCSNID"], errors="coerce").astype("Int64")

    cm = cm[cm["med_date_source"] != "UNANCHORED"].copy()
    print(f"  After UNANCHORED filter: {len(cm):,} rows")

    cm_events = cm[["PATID", "PATENCCSNID", "med_date",
                    "med_class", "med_name_normalized"]]
    prior = patient_events(anchor, cm_events)
    print(f"  Patient CM rows (anchor + all history): {len(prior):,}")

    anchor_csn = anchor["PATENCCSNID"].values
    out = pd.DataFrame({"PATENCCSNID": anchor_csn}).set_index("PATENCCSNID")

    def fill0(s):
        return s.reindex(anchor_csn, fill_value=0)

    def any_in_class(df, cls):
        m = df[df["med_class"] == cls]
        return fill0(m.groupby("PATENCCSNID_anchor").size().gt(0).astype(int))

    if prior.empty:
        for col in [
            "cm_any_opioid_ever", "cm_any_benzo_ever",
            "cm_opioid_benzo_combo_ever",
            "cm_n_distinct_opioids_ever", "cm_n_distinct_benzos_ever",
            "cm_any_buprenorphine_ever", "cm_any_methadone_ever",
            "cm_any_naltrexone_ever", "cm_any_naloxone_ever",
        ]:
            out[col] = 0
    else:
        out["cm_any_opioid_ever"]        = any_in_class(prior, "opioid")
        out["cm_any_benzo_ever"]         = any_in_class(prior, "benzodiazepine")
        out["cm_any_buprenorphine_ever"] = any_in_class(prior, "buprenorphine")
        out["cm_any_methadone_ever"]     = any_in_class(prior, "methadone")
        out["cm_any_naltrexone_ever"]    = any_in_class(prior, "naltrexone")
        out["cm_any_naloxone_ever"]      = any_in_class(prior, "naloxone")

        out["cm_opioid_benzo_combo_ever"] = (
            (out["cm_any_opioid_ever"] == 1) & (out["cm_any_benzo_ever"] == 1)
        ).astype(int)

        opi = prior[prior["med_class"] == "opioid"]
        bzd = prior[prior["med_class"] == "benzodiazepine"]
        out["cm_n_distinct_opioids_ever"] = fill0(
            opi.groupby("PATENCCSNID_anchor")["med_name_normalized"].nunique()
        )
        out["cm_n_distinct_benzos_ever"] = fill0(
            bzd.groupby("PATENCCSNID_anchor")["med_name_normalized"].nunique()
        )

    out = out.reset_index()
    qc_features(out, "Block 4.1 — Current Meds (v2)")
    save_block(out, "features_block4_cm")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Block 4.2 — Medication Administration (MAR)
# ─────────────────────────────────────────────────────────────────────────────
def build_block4_mar() -> pd.DataFrame:
    print("=== Block 4.2: MAR (v2) ===")
    anchor = load_anchor()
    mar = pd.read_csv(CLEAN_DIR / "medication_admin_clean.csv")
    mar["admin_time"]  = pd.to_datetime(mar["admin_time"], errors="coerce")
    mar["PATENCCSNID"] = pd.to_numeric(mar["PATENCCSNID"], errors="coerce").astype("Int64")

    mar = mar[mar["is_true_admin"].fillna(False)].copy()
    print(f"  After is_true_admin filter: {len(mar):,} rows")

    mar_events = mar[["PATID", "PATENCCSNID", "admin_time",
                      "med_class", "med_name_normalized"]]
    prior = patient_events(anchor, mar_events)
    prior_30 = patient_events_window(anchor, mar_events, "admin_time",
                                     days_back=30)
    print(f"  Patient MAR rows ever (anchor + all history): {len(prior):,}")
    print(f"  Patient MAR rows within 30d of index_time:    {len(prior_30):,}")

    anchor_csn = anchor["PATENCCSNID"].values
    out = pd.DataFrame({"PATENCCSNID": anchor_csn}).set_index("PATENCCSNID")

    def fill0(s):
        return s.reindex(anchor_csn, fill_value=0)

    def any_in_class(df, cls):
        m = df[df["med_class"] == cls]
        return fill0(m.groupby("PATENCCSNID_anchor").size().gt(0).astype(int))

    if prior.empty:
        for col in [
            "mar_any_opioid_ever", "mar_n_opioid_admin_ever",
            "mar_any_benzo_ever", "mar_n_benzo_admin_ever",
            "mar_opioid_benzo_combo_ever",
            "mar_any_buprenorphine_ever", "mar_any_methadone_ever",
            "mar_any_naloxone_ever",
            "mar_n_distinct_opioids_ever",
            "mar_any_opioid_30d",
        ]:
            out[col] = 0
    else:
        out["mar_any_opioid_ever"]        = any_in_class(prior, "opioid")
        out["mar_any_benzo_ever"]         = any_in_class(prior, "benzodiazepine")
        out["mar_any_buprenorphine_ever"] = any_in_class(prior, "buprenorphine")
        out["mar_any_methadone_ever"]     = any_in_class(prior, "methadone")
        out["mar_any_naloxone_ever"]      = any_in_class(prior, "naloxone")

        out["mar_opioid_benzo_combo_ever"] = (
            (out["mar_any_opioid_ever"] == 1) & (out["mar_any_benzo_ever"] == 1)
        ).astype(int)

        opi = prior[prior["med_class"] == "opioid"]
        bzd = prior[prior["med_class"] == "benzodiazepine"]
        out["mar_n_opioid_admin_ever"] = fill0(opi.groupby("PATENCCSNID_anchor").size())
        out["mar_n_benzo_admin_ever"]  = fill0(bzd.groupby("PATENCCSNID_anchor").size())
        out["mar_n_distinct_opioids_ever"] = fill0(
            opi.groupby("PATENCCSNID_anchor")["med_name_normalized"].nunique()
        )

        # 30d recency flag (kept because MAR is minute-precision)
        if prior_30.empty:
            out["mar_any_opioid_30d"] = 0
        else:
            out["mar_any_opioid_30d"] = any_in_class(prior_30, "opioid")

    out = out.reset_index()
    qc_features(out, "Block 4.2 — MAR (v2)")
    save_block(out, "features_block4_mar")
    return out
