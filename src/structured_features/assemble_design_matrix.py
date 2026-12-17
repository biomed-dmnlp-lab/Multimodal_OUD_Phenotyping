"""Assemble final design matrix from all feature blocks (v2).

Steps
-----
1. Load all block parquet files from data/processed/feature/structured/
2. Left-join onto anchor (encounter_index_time.csv) on PATENCCSNID
3. Join ground-truth labels (GT1_Opioid_Related_Binary) on PATENCCSNID
4. Patient-level train / val / test split  (70 / 15 / 15, random_state=42)
5. Apply missing-value fill policy
     - age_at_index: training-set median
     - all other columns: zero-fill
6. Save
     - X_structured_encounter.{parquet,csv}
     - encounter_metadata.{parquet,csv}
     - feature_dictionary.csv
     - feature_missingness_report.csv

v2 simplifications
------------------
* Single "history"/"ever" lookback (no 7d/30d/90d/365d windows
  except `mar_any_opioid_30d`, kept for MAR minute-precision).
* No days_since_* / has_prior_* (signal preserved via *_ever).
* No sentinel fill — all features are 0-fillable counts or binaries.
* Encounter-level OUD classification: anchor encounter's own dx/meds are
  legitimate inputs (no current-CSN exclusion, no time filter).

Total features: 74 (B1=17, B2=16, B3=17, B4.1=9, B4.2=10, B5=5)
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import FEAT_DIR, GT_PATH, load_anchor, save_block

RANDOM_STATE = 42


# ── Feature dictionary spec ────────────────────────────────────────────────────

def _row(name, block, source, raw, window, ftype, phase, leakage=False, notes=""):
    return dict(
        feature_name=name, block=block, source_table=source,
        raw_variables=raw, window=window, type=ftype,
        fill_policy=("median" if name == "age_at_index" else "zero"),
        phase=phase, leakage_sensitive=leakage, notes=notes,
    )


FEATURE_META: list[dict] = [
    # ── Block 1 — demographics (17) ────────────────────────────────────────────
    _row("age_at_index",               "Block 1", "demographics_clean.csv", "PATIENT_DOB,index_time", "current", "continuous", "v1 core", notes="floor((index_time-DOB)/365.25)"),
    _row("gender_female",              "Block 1", "demographics_clean.csv", "PATIENT_GENDER",         "current", "binary",     "v1 core"),
    _row("gender_male",                "Block 1", "demographics_clean.csv", "PATIENT_GENDER",         "current", "binary",     "v1 core"),
    _row("gender_other_unknown",       "Block 1", "demographics_clean.csv", "PATIENT_GENDER",         "current", "binary",     "v1 core"),
    _row("race_white",                 "Block 1", "demographics_clean.csv", "PATIENT_RACE",           "current", "binary",     "v1 core"),
    _row("race_black",                 "Block 1", "demographics_clean.csv", "PATIENT_RACE",           "current", "binary",     "v1 core"),
    _row("race_asian",                 "Block 1", "demographics_clean.csv", "PATIENT_RACE",           "current", "binary",     "v1 core"),
    _row("race_other",                 "Block 1", "demographics_clean.csv", "PATIENT_RACE",           "current", "binary",     "v1 core"),
    _row("race_unknown",               "Block 1", "demographics_clean.csv", "PATIENT_RACE",           "current", "binary",     "v1 core"),
    _row("ethnicity_hispanic",         "Block 1", "demographics_clean.csv", "PATIENT_ETHNICITY",      "current", "binary",     "v1 core"),
    _row("ethnicity_non_hispanic",     "Block 1", "demographics_clean.csv", "PATIENT_ETHNICITY",      "current", "binary",     "v1 core"),
    _row("ethnicity_unknown",          "Block 1", "demographics_clean.csv", "PATIENT_ETHNICITY",      "current", "binary",     "v1 core"),
    _row("marital_married",            "Block 1", "demographics_clean.csv", "MARITAL_STATUS",         "current", "binary",     "v1 optional"),
    _row("marital_single",             "Block 1", "demographics_clean.csv", "MARITAL_STATUS",         "current", "binary",     "v1 optional"),
    _row("marital_divorced_separated", "Block 1", "demographics_clean.csv", "MARITAL_STATUS",         "current", "binary",     "v1 optional"),
    _row("marital_widowed",            "Block 1", "demographics_clean.csv", "MARITAL_STATUS",         "current", "binary",     "v1 optional"),
    _row("marital_unknown",            "Block 1", "demographics_clean.csv", "MARITAL_STATUS",         "current", "binary",     "v1 optional"),

    # ── Block 2 — care setting / utilization (16) ──────────────────────────────
    _row("current_source_ED",          "Block 2", "encounters_clean.csv", "encounter_source",    "current", "binary",     "v1 core"),
    _row("current_source_inpatient",   "Block 2", "encounters_clean.csv", "encounter_source",    "current", "binary",     "v1 core", notes="Inpatient or Inpatient_Psych"),
    _row("current_source_outpatient",  "Block 2", "encounters_clean.csv", "encounter_source",    "current", "binary",     "v1 core"),
    _row("current_source_unknown",     "Block 2", "encounters_clean.csv", "encounter_source",    "current", "binary",     "v1 core"),
    _row("current_is_ed_to_inpatient", "Block 2", "encounters_clean.csv", "is_ed_to_inpatient",  "current", "binary",     "v1 core"),
    _row("current_los_days",           "Block 2", "encounters_clean.csv", "los_days",            "current", "continuous", "v1 core", notes="0-filled non-inpatient"),
    _row("current_deptspec_emergency", "Block 2", "encounters_clean.csv", "DEPARTMENT_SPECIALTY","current", "binary",     "v1 optional", notes="~50% coverage"),
    _row("current_deptspec_psych",     "Block 2", "encounters_clean.csv", "DEPARTMENT_SPECIALTY","current", "binary",     "v1 optional"),
    _row("current_deptspec_primarycare","Block 2","encounters_clean.csv", "DEPARTMENT_SPECIALTY","current", "binary",     "v1 optional"),
    _row("current_deptspec_pain",      "Block 2", "encounters_clean.csv", "DEPARTMENT_SPECIALTY","current", "binary",     "v1 optional"),
    _row("current_deptspec_unknown",   "Block 2", "encounters_clean.csv", "DEPARTMENT_SPECIALTY","current", "binary",     "v1 optional", notes="1 if null"),
    _row("n_ED_history",               "Block 2", "encounters_clean.csv", "encounter_source,encounter_date", "history", "count", "v2 core"),
    _row("n_inpatient_history",        "Block 2", "encounters_clean.csv", "encounter_source,encounter_date", "history", "count", "v2 core"),
    _row("n_outpatient_history",       "Block 2", "encounters_clean.csv", "encounter_source,encounter_date", "history", "count", "v2 core"),
    _row("n_encounters_history",       "Block 2", "encounters_clean.csv", "encounter_date",                  "history", "count", "v2 core", notes="all types"),
    _row("n_hosp_days_history",        "Block 2", "encounters_clean.csv", "los_days,encounter_date",         "history", "continuous", "v2 core", notes="sum los_days for inpatient history"),

    # ── Block 3 — diagnoses (17) ───────────────────────────────────────────────
    _row("dx_depression_ever",         "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core"),
    _row("dx_anxiety_ever",            "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core"),
    _row("dx_bipolar_ever",            "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core"),
    _row("dx_psychotic_ever",          "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core"),
    _row("dx_PTSD_ever",               "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 optional"),
    _row("dx_alcohol_use_ever",        "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core"),
    _row("dx_stimulant_use_ever",      "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 optional"),
    _row("dx_cannabis_use_ever",       "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 optional"),
    _row("dx_sedative_use_ever",       "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 optional"),
    _row("dx_chronic_pain_ever",       "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core"),
    _row("dx_opioid_use_ever",         "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core", notes="opioid_related/overdose/withdrawal; prior-encounter only"),
    _row("dx_other_SUD_ever",          "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "binary", "v2 core", notes="any SUD group incl. opioid"),
    _row("n_psych_dx_ever",            "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "count",  "v2 core"),
    _row("n_SUD_dx_ever",              "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "count",  "v2 core", notes="incl. opioid groups"),
    _row("n_opioid_dx_ever",           "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "count",  "v2 core", notes="prior-encounter opioid dx count"),
    _row("n_pain_dx_ever",             "Block 3", "encounter_diagnoses_clean.csv", "diagnosis_group,dx_date", "ever", "count",  "v2 core"),
    _row("n_distinct_dx_codes_ever",   "Block 3", "encounter_diagnoses_clean.csv", "DIAGNOSIS_CODE,dx_date",  "ever", "count",  "v2 core"),

    # ── Block 4.1 — current meds (9) ───────────────────────────────────────────
    _row("cm_any_opioid_ever",         "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core"),
    _row("cm_any_benzo_ever",          "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core"),
    _row("cm_opioid_benzo_combo_ever", "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core", notes="both classes present"),
    _row("cm_n_distinct_opioids_ever", "Block 4.1", "current_meds_clean.csv", "med_class,med_name_normalized,med_date","ever", "count",  "v2 core"),
    _row("cm_n_distinct_benzos_ever",  "Block 4.1", "current_meds_clean.csv", "med_class,med_name_normalized,med_date","ever", "count",  "v2 core"),
    _row("cm_any_buprenorphine_ever",  "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core", notes="MAT"),
    _row("cm_any_methadone_ever",      "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core", notes="MAT"),
    _row("cm_any_naltrexone_ever",     "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core", notes="MAT"),
    _row("cm_any_naloxone_ever",       "Block 4.1", "current_meds_clean.csv", "med_class,med_date",                    "ever", "binary", "v2 core", notes="rescue med"),

    # ── Block 4.2 — MAR (10) ───────────────────────────────────────────────────
    _row("mar_any_opioid_ever",        "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "binary", "v2 core", notes="true-admin only"),
    _row("mar_any_opioid_30d",         "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "30d",  "binary", "v2 core", notes="recency flag (MAR minute-precision)"),
    _row("mar_n_opioid_admin_ever",    "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "count",  "v2 core"),
    _row("mar_any_benzo_ever",         "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "binary", "v2 core"),
    _row("mar_n_benzo_admin_ever",     "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "count",  "v2 core"),
    _row("mar_opioid_benzo_combo_ever","Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "binary", "v2 core", notes="both classes administered"),
    _row("mar_any_buprenorphine_ever", "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "binary", "v2 core", notes="MAT"),
    _row("mar_any_methadone_ever",     "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "binary", "v2 core", notes="MAT"),
    _row("mar_any_naloxone_ever",      "Block 4.2", "medication_admin_clean.csv", "med_class,admin_time,is_true_admin",          "ever", "binary", "v2 core", notes="rescue"),
    _row("mar_n_distinct_opioids_ever","Block 4.2", "medication_admin_clean.csv", "med_class,med_name_normalized,admin_time,is_true_admin", "ever", "count", "v2 core", notes="polypharmacy"),

    # ── Block 5 — anchor-encounter ICD-10 opioid identification, variant rule (5) ─
    _row("icd_oud",                          "Block 5", "HEAL_ground_truth.csv", "All_ICD_Codes", "current", "binary", "v3 core", leakage=True, notes="any F11.1*/F11.2*"),
    _row("icd_class_non_related",            "Block 5", "HEAL_ground_truth.csv", "All_ICD_Codes", "current", "binary", "v3 core", leakage=True, notes="variant 4-class one-hot: no OUD/OD code"),
    _row("icd_class_related_no_overdose",    "Block 5", "HEAL_ground_truth.csv", "All_ICD_Codes", "current", "binary", "v3 core", leakage=True, notes="variant 4-class one-hot: OUD, no OD"),
    _row("icd_class_overdose_unintentional", "Block 5", "HEAL_ground_truth.csv", "All_ICD_Codes", "current", "binary", "v3 core", leakage=True, notes="variant 4-class one-hot: ^T40\\.[0-4](X[1-4]|\\d[1-4]|\\dX), not intentional"),
    _row("icd_class_overdose_intentional",   "Block 5", "HEAL_ground_truth.csv", "All_ICD_Codes", "current", "binary", "v3 core", leakage=True, notes="variant 4-class one-hot: ^T40\\.[0-4](X2|\\d2)"),
]


# ── Main assembler ─────────────────────────────────────────────────────────────

def assemble() -> pd.DataFrame:
    print("=== Assembling design matrix (v2) ===")
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    anchor = load_anchor()

    def load_block(name: str) -> pd.DataFrame:
        path = FEAT_DIR / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing block file: {path}\n"
                f"Run the corresponding build_block*.py script first."
            )
        return pd.read_parquet(path)

    b1  = load_block("features_block1")
    b2  = load_block("features_block2")
    b3  = load_block("features_block3")
    b4c = load_block("features_block4_cm")
    b4m = load_block("features_block4_mar")
    b5  = load_block("features_block5_icd")

    X = (
        anchor[["PATID", "PATENCCSNID", "index_time", "n_notes", "note_types"]]
        .merge(b1,  on="PATENCCSNID", how="left")
        .merge(b2,  on="PATENCCSNID", how="left")
        .merge(b3,  on="PATENCCSNID", how="left")
        .merge(b4c, on="PATENCCSNID", how="left")
        .merge(b4m, on="PATENCCSNID", how="left")
        .merge(b5,  on="PATENCCSNID", how="left")
    )
    print(f"  After merge: {X.shape[0]} rows × {X.shape[1]} cols")

    # ── Join ground-truth labels ───────────────────────────────────────────────
    gt = pd.read_csv(GT_PATH)
    gt = gt.rename(columns={"CSN": "PATENCCSNID"})[
        ["PATENCCSNID", "GT1_Opioid_Related_Binary", "GT2_Diagnosis_Opioid_Related"]
    ]
    X = X.merge(gt, on="PATENCCSNID", how="left")
    n_labeled = X["GT1_Opioid_Related_Binary"].notna().sum()
    print(f"  Encounters with GT1 label: {n_labeled} / {len(X)}")

    # ── Patient-level 70/15/15 split ───────────────────────────────────────────
    unique_patients = X["PATID"].unique()
    train_pats, valtest_pats = train_test_split(
        unique_patients, test_size=0.30, random_state=RANDOM_STATE
    )
    val_pats, test_pats = train_test_split(
        valtest_pats, test_size=0.50, random_state=RANDOM_STATE
    )
    split_map = (
        {p: "train" for p in train_pats}
        | {p: "val"   for p in val_pats}
        | {p: "test"  for p in test_pats}
    )
    X["split"] = X["PATID"].map(split_map)
    print(f"  Split counts: {X['split'].value_counts().to_dict()}")

    # ── Feature columns (exclude metadata) ─────────────────────────────────────
    meta_cols  = ["PATID", "PATENCCSNID", "index_time", "n_notes", "note_types",
                  "GT1_Opioid_Related_Binary", "GT2_Diagnosis_Opioid_Related", "split"]
    feat_names = [c for c in X.columns if c not in meta_cols]

    # ── Missing-value fill (simple v2 policy: median for age, zero for all else) ─
    train_mask = X["split"] == "train"
    age_median = X.loc[train_mask, "age_at_index"].median()
    X["age_at_index"] = X["age_at_index"].fillna(age_median)
    print(f"  age_at_index training median used for fill: {age_median:.1f}")

    other_cols = [c for c in feat_names if c != "age_at_index"]
    X[other_cols] = X[other_cols].fillna(0)

    # ── Outputs ────────────────────────────────────────────────────────────────
    X_feat = X[["PATENCCSNID"] + feat_names].copy()
    meta   = X[meta_cols].copy()

    save_block(X_feat, "X_structured_encounter")
    save_block(meta,   "encounter_metadata")

    feat_dict = pd.DataFrame(FEATURE_META)
    feat_dict.to_csv(FEAT_DIR / "feature_dictionary.csv", index=False)
    print(f"  [saved] feature_dictionary.csv  ({len(feat_dict)} features)")

    miss = X_feat[feat_names].isnull().mean().mul(100).round(2).reset_index()
    miss.columns = ["feature_name", "nan_pct"]
    miss = miss.sort_values("nan_pct", ascending=False)
    miss.to_csv(FEAT_DIR / "feature_missingness_report.csv", index=False)
    print(f"  [saved] feature_missingness_report.csv")

    print("\n=== Assembly complete ===")
    print(f"  Feature matrix shape: {X_feat.shape}")
    print(f"  Label distribution (GT1):\n{X['GT1_Opioid_Related_Binary'].value_counts(dropna=False).to_string()}")

    return X_feat
