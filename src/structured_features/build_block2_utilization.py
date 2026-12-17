"""Block 2 — Care setting and historical utilization features (v2).

Output: data/processed/feature/structured/features_block2.{parquet,csv}
Key:    PATENCCSNID (one row per anchor encounter)

v2 changes vs v1
----------------
* Multi-window counts (30d / 90d) collapsed to a single "history" lookback.
* Removed `days_since_last_*` (sentinel 9999) + `has_prior_*` companions.
* Removed `n_psych_enc_90d`, `any_psych_enc_365d`, `any_hosp_90d` (redundant).
* Encounter-level OUD classification: counts include the anchor encounter
  itself (no current-CSN exclusion, no time filter).

Feature list (16)
-----------------
2.1 Current encounter context  (11)
    current_source_{ED,inpatient,outpatient,unknown}
    current_is_ed_to_inpatient, current_los_days
    current_deptspec_{emergency,psych,primarycare,pain,unknown}
2.2 Historical utilization counts  (5)
    n_ED_history, n_inpatient_history, n_outpatient_history,
    n_encounters_history, n_hosp_days_history
"""

import pandas as pd

from .utils import CLEAN_DIR, load_anchor, patient_events, qc_features, save_block

INPATIENT_SRCS = {"Inpatient", "Inpatient_Psych"}


def build_block2() -> pd.DataFrame:
    print("=== Block 2: Care Setting & Utilization (v2) ===")
    anchor = load_anchor()
    enc    = pd.read_csv(CLEAN_DIR / "encounters_clean.csv")

    enc["PATENCCSNID"]    = enc["PATENCCSNID"].astype("Int64")
    enc["encounter_date"] = pd.to_datetime(enc["encounter_date"], errors="coerce")
    enc["los_days"]       = pd.to_numeric(enc["los_days"], errors="coerce")

    anchor_csn = anchor["PATENCCSNID"].values

    # ── 2.1  Current encounter features ────────────────────────────────────────
    cur = anchor[["PATID", "PATENCCSNID", "index_time"]].merge(
        enc[[
            "PATENCCSNID", "encounter_source", "los_days",
            "DEPARTMENT_SPECIALTY", "is_ed_to_inpatient",
        ]],
        on="PATENCCSNID",
        how="left",
    )

    out = cur[["PATENCCSNID"]].copy()
    src = cur["encounter_source"]
    out["current_source_ED"]          = (src == "ED").astype(int)
    out["current_source_inpatient"]   = src.isin(INPATIENT_SRCS).astype(int)
    out["current_source_outpatient"]  = (src == "Outpatient").astype(int)
    out["current_source_unknown"]     = (src == "Unknown").astype(int)
    out["current_is_ed_to_inpatient"] = cur["is_ed_to_inpatient"].fillna(False).astype(int)
    out["current_los_days"]           = cur["los_days"].fillna(0)

    spec = cur["DEPARTMENT_SPECIALTY"].fillna("")
    out["current_deptspec_emergency"]   = spec.str.contains("Emergency", case=False, na=False).astype(int)
    out["current_deptspec_psych"]       = spec.str.contains(r"Behavioral|Psych", case=False, na=False, regex=True).astype(int)
    out["current_deptspec_primarycare"] = spec.str.contains(r"Primary|Family",   case=False, na=False, regex=True).astype(int)
    out["current_deptspec_pain"]        = spec.str.contains("Pain", case=False, na=False).astype(int)
    out["current_deptspec_unknown"]     = cur["DEPARTMENT_SPECIALTY"].isna().astype(int)

    out = out.set_index("PATENCCSNID")

    # ── 2.2  Patient-level utilization (all encounters, anchor included) ──────
    enc_events = enc[["PATID", "PATENCCSNID", "encounter_date",
                      "encounter_source", "los_days"]]
    prior = patient_events(anchor, enc_events)

    def fill0(s):
        return s.reindex(anchor_csn, fill_value=0)

    if prior.empty:
        zero = pd.Series(0, index=anchor_csn)
        out["n_ED_history"]         = zero
        out["n_inpatient_history"]  = zero
        out["n_outpatient_history"] = zero
        out["n_encounters_history"] = zero
        out["n_hosp_days_history"]  = zero.astype(float)
    else:
        counts = prior.groupby("PATENCCSNID_anchor").agg(
            n_ED=("encounter_source",        lambda x: (x == "ED").sum()),
            n_inpatient=("encounter_source", lambda x: x.isin(INPATIENT_SRCS).sum()),
            n_outpatient=("encounter_source",lambda x: (x == "Outpatient").sum()),
            n_all=("encounter_source",       "count"),
        )
        out["n_ED_history"]         = fill0(counts["n_ED"])
        out["n_inpatient_history"]  = fill0(counts["n_inpatient"])
        out["n_outpatient_history"] = fill0(counts["n_outpatient"])
        out["n_encounters_history"] = fill0(counts["n_all"])

        inp_only = prior[prior["encounter_source"].isin(INPATIENT_SRCS)]
        n_hosp_days = inp_only.groupby("PATENCCSNID_anchor")["los_days"].sum()
        out["n_hosp_days_history"]  = n_hosp_days.reindex(anchor_csn, fill_value=0)

    out = out.reset_index()
    qc_features(out, "Block 2 — Utilization (v2)")
    save_block(out, "features_block2")
    return out
