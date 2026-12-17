"""Raw RID456 EHR export -> cleaned tables in data/processed/clean/.

Used step by step by notebooks/00_1_data_preprocessing.ipynb. Every step reads
from ``raw_dir`` and writes to ``clean_dir`` (mapping tables go to
``clean_dir / "mappings"``).
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "processed" / "clean"
DATA_DICT_DIR = PROJECT_ROOT / "data" / "data_dict"
GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "processed" / "ground truth"

SENTINEL_YEAR = 1900


class QCLog:
    """Print QC messages and keep them for preprocessing_qc_log.txt."""

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, msg: str) -> None:
        print(msg)
        self.lines.append(msg)

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            f.write("\n".join(self.lines))
        print(f"\nQC log saved to {path}")


def _mappings_dir(clean_dir: Path) -> Path:
    path = clean_dir / "mappings"
    path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# Shared helpers
# =============================================================================

def replace_sentinel_dates(series: pd.Series) -> pd.Series:
    """Replace 1900-01-01 sentinel dates with NaT."""
    dt = pd.to_datetime(series, errors="coerce")
    dt[dt.dt.year == SENTINEL_YEAR] = pd.NaT
    return dt


def normalize_patid(series: pd.Series) -> pd.Series:
    """Strip leading 'Z' for consistency with notes_cleaned.csv."""
    return series.astype(str).str.replace(r"^Z", "", regex=True)


def strip_salt_suffixes(name: str) -> str:
    """Remove common salt/formulation suffixes for med-class matching."""
    if not isinstance(name, str):
        return ""
    name = name.lower().strip()
    patterns = [
        r"\s+(hcl|hydrochloride|fumarate|sulfate|maleate|tartrate|acetate|"
        r"citrate|mesylate|besylate|succinate|phosphate|bromide|chloride|"
        r"sodium|potassium|calcium|monohydrate|dihydrate|hemihydrate|anhydrous)(\s|/|$)",
        r"\s+\d+(\.\d+)?\s*(mg|mcg|ug|g|ml|%|units?)",
        r"\s+(er|xr|cr|sr|dr|ir|la|xl|xt|cd)\b",
    ]
    for p in patterns:
        name = re.sub(p, " ", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def assign_med_class(name_normalized: str) -> str:
    """
    Return the most specific matching medication class.
    Priority: naloxone > naltrexone > buprenorphine > methadone > opioid > benzodiazepine > other
    """
    n = name_normalized
    if not n:
        return "other"
    if "naloxone" in n:
        return "naloxone"
    if "naltrexone" in n:
        return "naltrexone"
    if "buprenorphine" in n:
        return "buprenorphine"
    if "methadone" in n:
        return "methadone"
    opioid_kw = [
        "morphine", "oxycodone", "hydrocodone", "fentanyl", "tramadol",
        "codeine", "hydromorphone", "oxymorphone", "tapentadol", "meperidine",
        "sufentanil", "alfentanil", "remifentanil", "butorphanol", "pentazocine",
    ]
    if any(k in n for k in opioid_kw):
        return "opioid"
    benzo_kw = [
        "alprazolam", "lorazepam", "diazepam", "clonazepam", "temazepam",
        "oxazepam", "chlordiazepoxide", "midazolam", "triazolam", "flurazepam",
        "clorazepate", "estazolam",
    ]
    if any(k in n for k in benzo_kw):
        return "benzodiazepine"
    return "other"


# =============================================================================
# Data dictionary of the raw export
# =============================================================================

def build_data_dictionary(raw_dir: Path = RAW_DIR, out_dir: Path = DATA_DICT_DIR) -> pd.DataFrame:
    """Column-level summary of every raw CSV (full + no-example-values versions)."""
    all_dicts = []
    for file in glob.glob(str(raw_dir / "*.csv")):
        table_name = os.path.basename(file).replace(".csv", "")
        print(f"Processing {table_name} ...")
        df = pd.read_csv(file, low_memory=False)
        row_count = len(df)
        for col in df.columns:
            series = df[col]
            examples = series.dropna().astype(str).unique()[:3]
            col_dict = {
                "TableName": table_name,
                "RowCount": row_count,
                "ColumnName": col,
                "DataType": str(series.dtype),
                "ValidCount": series.notna().sum(),
                "NAcount": series.isna().sum(),
                "UniqueCount": series.nunique(dropna=True),
                "ExampleValues": "; ".join(examples),
            }
            if pd.api.types.is_integer_dtype(series) or pd.api.types.is_float_dtype(series):
                col_dict["Min"] = series.min(skipna=True)
                col_dict["Max"] = series.max(skipna=True)
                col_dict["Mean"] = series.mean(skipna=True)
            else:
                col_dict["Min"] = None
                col_dict["Max"] = None
                col_dict["Mean"] = None
            all_dicts.append(col_dict)

    dict_df = pd.DataFrame(all_dicts)
    out_dir.mkdir(parents=True, exist_ok=True)
    dict_df.to_csv(out_dir / "EHR_DataDictionary_full.csv", index=False)
    dict_df.drop(columns=["ExampleValues"]).to_csv(out_dir / "EHR_DataDictionary_clean.csv", index=False)
    print(f"Data dictionary saved to {out_dir}")
    return dict_df


# =============================================================================
# Step 1: Demographics
# =============================================================================

def map_race(r):
    if pd.isna(r): return "race_unknown"
    r = str(r).strip()
    if r == "White": return "race_white"
    if r == "Black or African American": return "race_black"
    if r == "Asian": return "race_asian"
    if r in ("Decline to Answer", "Unknown"): return "race_unknown"
    return "race_other"  # AIAN, NHOPI, Other


def map_eth(e):
    if pd.isna(e): return "ethnicity_unknown"
    e = str(e).strip()
    if "Hispanic" in e and "Not" not in e: return "ethnicity_hispanic"
    if "Not Hispanic" in e: return "ethnicity_non_hispanic"
    return "ethnicity_unknown"


def map_marital(m):
    if pd.isna(m): return "marital_unknown"
    m = str(m).strip()
    if m == "Married": return "marital_married"
    if m == "Single": return "marital_single"
    if m in ("Divorced", "Separated", "Legally Separated"): return "marital_divorced_separated"
    if m == "Widowed": return "marital_widowed"
    return "marital_unknown"  # Significant Other, Other, Unknown, null


def clean_demographics(qc: QCLog, raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    qc("\n========== STEP 1: Demographics ==========")
    clean_dir.mkdir(parents=True, exist_ok=True)

    demo = pd.read_csv(raw_dir / "RID456_Demographics.csv")
    qc(f"Raw shape: {demo.shape}")

    dup_patid = demo[demo.duplicated("PATID", keep=False)]
    qc(f"Duplicate PATID rows: {len(dup_patid)} (unique PATIDs: {dup_patid['PATID'].nunique()})")
    demo = demo.drop_duplicates(subset="PATID", keep="first")
    qc(f"After dedup: {demo.shape}")

    demo["PATID"] = normalize_patid(demo["PATID"])
    demo["PATIENT_DOB"] = pd.to_datetime(demo["PATIENT_DOB"], errors="coerce")
    qc(f"PATIENT_DOB null after parse: {demo['PATIENT_DOB'].isna().sum()}")

    gender_map = {"Male": "Male", "Female": "Female"}
    demo["gender_cat"] = demo["PATIENT_GENDER"].map(gender_map).fillna("Other_Unknown")
    qc(f"gender_cat: {demo['gender_cat'].value_counts().to_dict()}")
    demo["race_cat"] = demo["PATIENT_RACE"].apply(map_race)
    qc(f"race_cat: {demo['race_cat'].value_counts().to_dict()}")
    demo["ethnicity_cat"] = demo["PATIENT_ETHNICITY"].apply(map_eth)
    qc(f"ethnicity_cat: {demo['ethnicity_cat'].value_counts().to_dict()}")
    demo["marital_cat"] = demo["PATIENT_MARITAL_STATUS"].apply(map_marital)
    qc(f"marital_cat: {demo['marital_cat'].value_counts().to_dict()}")

    demo_out = demo[[
        "PATID", "PATIENT_DOB",
        "gender_cat", "race_cat", "ethnicity_cat", "marital_cat",
        "PATIENT_STATUS", "PATIENT_DEATH_DATE", "PATIENT_VITALS_DEATH_DATE"
    ]].copy()
    demo_out.to_csv(clean_dir / "demographics_clean.csv", index=False)
    qc(f"Saved demographics_clean.csv — {demo_out.shape}")
    return demo_out


# =============================================================================
# Step 2: Encounters — deduplication + encounter source mapping
# =============================================================================

def map_source(row):
    et = str(row.get("ENCOUNTER_TYPE", "") or "").strip()
    est = str(row.get("ENCOUNTER_SUB_TYPE", "") or "").strip()
    if et in ("ED", "TRAUMA CENTER"):
        return "ED"
    if et in ("INPATIENT", "NEW BORN"):
        if "Psych" in est or "psych" in est:
            return "Inpatient_Psych"
        return "Inpatient"
    if et in ("URGENT", "ELECTIVE", "HOSPITAL OUTPATIENT", "AMBULATORY"):
        return "Outpatient"
    return "Unknown"


def clean_encounters(qc: QCLog, raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    """Collapse each CSN to one row.

    Most CSNs have two rows: a "Hospital Encounter" admin shell (sentinel dates)
    and the real clinical record. The clinical record is kept; the shell's
    ENCOUNTER_DATE / ENCOUNTER_TYPE become first_encounter_date /
    initial_encounter_type.
    """
    qc("\n========== STEP 2: Encounters ==========")
    mappings = _mappings_dir(clean_dir)

    enc = pd.read_csv(raw_dir / "RID456_Encounters.csv")
    qc(f"Raw shape: {enc.shape}, Unique PATENCCSNID: {enc['PATENCCSNID'].nunique()}")

    enc["PATID"] = normalize_patid(enc["PATID"])
    enc["adm_dt"] = replace_sentinel_dates(enc["ADMISSION_DATE"])
    enc["dis_dt"] = replace_sentinel_dates(enc["DISCHARGE_DATE"])
    enc["enc_dt"] = pd.to_datetime(enc["ENCOUNTER_DATE"], errors="coerce")
    enc["is_sentinel_adm"] = enc["adm_dt"].isna() & pd.to_datetime(
        enc["ADMISSION_DATE"], errors="coerce").dt.year.eq(SENTINEL_YEAR)
    enc["ENCOUNTER_CONVERTED"] = enc["ENCOUNTER_CONVERTED"].replace("", np.nan)
    enc["encounter_source"] = enc.apply(map_source, axis=1)

    mapping_rows = []
    for _, row in enc[["ENCOUNTER_TYPE", "ENCOUNTER_SUB_TYPE", "encounter_source"]].drop_duplicates().iterrows():
        mapping_rows.append(row.to_dict())
    pd.DataFrame(mapping_rows).sort_values(["encounter_source", "ENCOUNTER_TYPE", "ENCOUNTER_SUB_TYPE"])\
        .to_csv(mappings / "encounter_source_mapping.csv", index=False)

    enc["PATENCCSNID_str"] = enc["PATENCCSNID"].astype("Int64").astype(str)

    records_primary = []
    records_skipped = 0
    for csn, grp in enc.groupby("PATENCCSNID"):
        if len(grp) == 1:
            row = grp.iloc[0].copy()
            row["first_encounter_date"] = row["enc_dt"]
            row["initial_encounter_type"] = row["ENCOUNTER_TYPE"]
            records_primary.append(row)
        else:
            shell_mask = grp["is_sentinel_adm"] & (grp["ENCOUNTER_SUB_TYPE"] == "Hospital Encounter")
            if shell_mask.sum() == 1:
                shell = grp[shell_mask].iloc[0]
                primary = grp[~shell_mask].iloc[0].copy()
                primary["first_encounter_date"] = shell["enc_dt"]
                primary["initial_encounter_type"] = shell["ENCOUNTER_TYPE"]
            else:
                # Fallback: keep row with valid adm_dt; if tie, keep first
                valid = grp[grp["adm_dt"].notna()]
                if len(valid) >= 1:
                    primary = valid.iloc[0].copy()
                else:
                    primary = grp.iloc[0].copy()
                primary["first_encounter_date"] = grp["enc_dt"].min()
                primary["initial_encounter_type"] = grp["ENCOUNTER_TYPE"].iloc[0]
                records_skipped += 1
            records_primary.append(primary)

    qc(f"Edge-case CSNs (fallback logic used): {records_skipped}")

    enc_dedup = pd.DataFrame(records_primary).reset_index(drop=True)
    qc(f"After dedup: {enc_dedup.shape} rows, {enc_dedup['PATENCCSNID'].nunique()} unique CSNs")

    enc_dedup["los_days"] = (enc_dedup["dis_dt"] - enc_dedup["adm_dt"]).dt.days
    qc(f"LOS valid rows: {enc_dedup['los_days'].notna().sum()}, "
       f"range: {enc_dedup['los_days'].min():.0f}–{enc_dedup['los_days'].max():.0f} days")
    enc_dedup["is_ed_to_inpatient"] = enc_dedup["ENCOUNTER_CONVERTED"] == "ED_TO_INPATIENT"

    enc_out = enc_dedup[[
        "PATID", "PATENCCSNID", "INPATIENTDATAID",
        "enc_dt", "first_encounter_date", "adm_dt", "dis_dt",
        "los_days", "AGE_AT_ENCOUNTER",
        "encounter_source", "ENCOUNTER_TYPE", "ENCOUNTER_SUB_TYPE",
        "initial_encounter_type", "is_ed_to_inpatient",
        "DEPARTMENT", "DEPARTMENT_SPECIALTY", "DEPARTMENT_LOCATION",
        "ENCOUNTER_CONVERTED", "ED_EPIDODE", "ARRIVAL_TO_ED"
    ]].rename(columns={
        "enc_dt": "encounter_date",
        "adm_dt": "admission_date",
        "dis_dt": "discharge_date",
    })
    enc_out.to_csv(clean_dir / "encounters_clean.csv", index=False)
    qc(f"Saved encounters_clean.csv — {enc_out.shape}")
    qc(f"encounter_source distribution: {enc_out['encounter_source'].value_counts().to_dict()}")
    return enc_out


# =============================================================================
# Step 3: EncounterDiagnoses — date fallback + group assignment + opioid flag
# =============================================================================

DIAG_GROUPS = {
    "depression":     (["F32", "F33"], ["depress"]),
    "anxiety":        (["F40", "F41"], ["anxiety", "panic", "phobia"]),
    "bipolar":        (["F31"],        ["bipolar"]),
    "psychotic":      (["F20", "F21", "F22", "F23", "F24", "F25", "F28", "F29"],
                       ["psychosis", "schizophreni", "schizoaffect"]),
    "PTSD":           (["F43.1"],      ["ptsd", "post.traumatic stress"]),
    "alcohol_use":    (["F10"],        ["alcohol use", "alcohol depend", "alcohol abus"]),
    "cannabis_use":   (["F12"],        ["cannabis", "marijuana"]),
    "sedative_use":   (["F13"],        ["sedative", "benzodiazepine use"]),
    "stimulant_use":  (["F14", "F15"], ["stimulant", "amphetamine", "cocaine"]),
    "other_SUD":      (["F16", "F17", "F18", "F19"], ["substance use", "polysubstance"]),
    "chronic_pain":   (["G89", "M54", "M79", "M48"], ["chronic pain", "neuropathic pain",
                                                      "back pain", "fibromyal"]),
    # Leakage-sensitive — flagged but kept separate
    "opioid_related":  (["F11"],       ["opioid use", "opioid depend", "opioid abus"]),
    "opioid_overdose": (["T40.0", "T40.1", "T40.2", "T40.3", "T40.4", "T40.6"],
                        ["opioid overdose", "opioid poison"]),
    "opioid_withdrawal": (["F11.23", "F11.93", "F11.13"], ["opioid withdrawal"]),
}

OPIOID_GROUPS = {"opioid_related", "opioid_overdose", "opioid_withdrawal"}
OPIOID_ICD_PREFIXES = ["F11", "T40.0", "T40.1", "T40.2", "T40.3", "T40.4", "T40.6", "Z79.891"]


def assign_diag_group(code, name):
    code = str(code) if pd.notna(code) else ""
    name_l = str(name).lower() if pd.notna(name) else ""
    matched = []
    for grp, (prefixes, keywords) in DIAG_GROUPS.items():
        code_match = any(code.startswith(p) for p in prefixes)
        kw_match = any(re.search(k, name_l) for k in keywords)
        if code_match or kw_match:
            matched.append(grp)
    if not matched:
        return "other"
    # If multiple: prefer non-opioid groups for leakage safety labeling
    non_opioid = [g for g in matched if g not in OPIOID_GROUPS]
    return ",".join(non_opioid) if non_opioid else ",".join(matched)


def clean_diagnoses(qc: QCLog, raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    qc("\n========== STEP 3: EncounterDiagnoses ==========")
    mappings = _mappings_dir(clean_dir)

    dx = pd.read_csv(raw_dir / "RID456_EncounterDiagnoses.csv")
    qc(f"Raw shape: {dx.shape}")
    dx["PATID"] = normalize_patid(dx["PATID"])

    # Date: DIAGNOSES_DATE → fallback to ADMISSION_DATE
    dx["dx_date_raw"] = pd.to_datetime(dx["DIAGNOSES_DATE"], errors="coerce")
    dx["adm_date_raw"] = pd.to_datetime(dx["ADMISSION_DATE"], errors="coerce")
    dx["dx_date"] = dx["dx_date_raw"].combine_first(dx["adm_date_raw"])
    dx["dx_date_source"] = np.where(
        dx["dx_date_raw"].notna(), "DIAGNOSES_DATE",
        np.where(dx["adm_date_raw"].notna(), "ADMISSION_DATE_FALLBACK", "MISSING")
    )
    qc(f"dx_date_source: {dx['dx_date_source'].value_counts().to_dict()}")

    dx["diagnosis_group"] = dx.apply(
        lambda r: assign_diag_group(r["DIAGNOSIS_CODE"], r["DIAGNOSES_NAME"]), axis=1
    )
    dx["is_opioid_related"] = dx["DIAGNOSIS_CODE"].apply(
        lambda c: any(str(c).startswith(p) for p in OPIOID_ICD_PREFIXES)
    )
    qc(f"is_opioid_related rows: {dx['is_opioid_related'].sum()}")
    qc(f"diagnosis_group top10: {dx['diagnosis_group'].value_counts().head(10).to_dict()}")

    dx["PRINCIPAL_DIAGNOSES"] = dx["PRINCIPAL_DIAGNOSES"].replace("", np.nan)

    diag_map_rows = []
    for grp, (prefixes, keywords) in DIAG_GROUPS.items():
        diag_map_rows.append({
            "group_name": grp,
            "icd_prefixes": "|".join(prefixes),
            "keywords": "|".join(keywords),
            "is_opioid_leakage_sensitive": grp in OPIOID_GROUPS
        })
    pd.DataFrame(diag_map_rows).to_csv(mappings / "diagnosis_mapping.csv", index=False)

    dx_out = dx[[
        "PATID", "PATENCCSNID", "INPATIENTDATAID",
        "dx_date", "dx_date_source",
        "ENCOUNTER_TYPE", "AGE_AT_ENCOUNTER",
        "DIAGNOSIS_CODE", "DIAGNOSES_NAME", "DIAGNOSES_LEVEL",
        "PRINCIPAL_DIAGNOSES", "diagnosis_group", "is_opioid_related",
    ]].copy()
    dx_out.to_csv(clean_dir / "encounter_diagnoses_clean.csv", index=False)
    qc(f"Saved encounter_diagnoses_clean.csv — {dx_out.shape}")
    return dx_out


# =============================================================================
# Step 4: CurrentMeds — sentinel date fix + timestamp recovery + med class
# =============================================================================

def med_date_logic(row):
    if pd.notna(row["adm_dt"]):
        return row["adm_dt"], "ADMISSION_DATE"
    elif pd.notna(row["enc_date_recovered"]):
        return row["enc_date_recovered"], "ENCOUNTER_DATE_RECOVERED"
    else:
        return pd.NaT, "UNANCHORED"


def get_med_name(row):
    """Fallback GENERIC_SIMPLE → GENERIC_NAME → NAME."""
    for col in ["CURRENT_MED_GENERIC_SIMPLE", "CURRENT_MED_GENERIC_NAME", "CURRENT_MED_NAME"]:
        v = row.get(col)
        if pd.notna(v) and str(v).strip():
            return str(v).strip()
    return ""


def clean_current_meds(qc: QCLog, enc_out: pd.DataFrame, raw_dir: Path = RAW_DIR,
                       clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    """``enc_out`` is the in-memory output of clean_encounters()."""
    qc("\n========== STEP 4: CurrentMeds ==========")

    cm = pd.read_csv(raw_dir / "RID456_CurrentMeds.csv")
    qc(f"Raw shape: {cm.shape}")
    cm["PATID"] = normalize_patid(cm["PATID"])

    cm["adm_dt"] = replace_sentinel_dates(cm["ADMISSION_DATE"])
    n_sentinel = cm["adm_dt"].isna().sum()
    qc(f"Sentinel ADMISSION_DATE replaced with NaT: {n_sentinel} rows ({n_sentinel/len(cm)*100:.1f}%)")

    # Recover encounter timestamp from encounters_clean via PATENCCSNID
    enc_ts = enc_out[["PATENCCSNID", "encounter_date"]].drop_duplicates("PATENCCSNID")
    enc_ts = enc_ts.rename(columns={"encounter_date": "enc_date_recovered"})
    cm = cm.merge(enc_ts, on="PATENCCSNID", how="left")

    results = cm.apply(med_date_logic, axis=1)
    cm["med_date"] = [r[0] for r in results]
    cm["med_date_source"] = [r[1] for r in results]
    qc(f"med_date_source: {cm['med_date_source'].value_counts().to_dict()}")
    n_unanchored = (cm["med_date_source"] == "UNANCHORED").sum()
    qc(f"Temporally unanchored rows (excluded from windowed features): {n_unanchored}")

    cm["med_name_raw"] = cm.apply(get_med_name, axis=1)
    cm["med_name_normalized"] = cm["med_name_raw"].apply(strip_salt_suffixes)
    cm["med_class"] = cm["med_name_normalized"].apply(assign_med_class)
    qc(f"med_class (top classes): {cm['med_class'].value_counts().head(8).to_dict()}")

    cm_out = cm[[
        "PATID", "PATENCCSNID", "ADMISSION_DATE",
        "med_date", "med_date_source",
        "CURRENT_MED_NAME", "med_name_normalized", "med_class",
        "CURRENT_MED_ACTIVE_YN", "CURRENT_MED_LINE",
    ]].copy()
    cm_out.to_csv(clean_dir / "current_meds_clean.csv", index=False)
    qc(f"Saved current_meds_clean.csv — {cm_out.shape}")
    return cm_out


# =============================================================================
# Step 5: MedicationAdmin — MAR_ADMIN_TIME + action filter + med class
# =============================================================================

TRUE_ADMIN_ACTIONS = {
    "Given", "New Bag", "Bolus from Bag", "Patch Applied",
    "Restarted", "Rate Verify", "Rate Change",
}

MED_CLASS_KEYWORDS = {
    "opioid":          ["morphine", "oxycodone", "hydrocodone", "fentanyl", "tramadol",
                        "codeine", "hydromorphone", "oxymorphone", "tapentadol", "meperidine"],
    "benzodiazepine":  ["alprazolam", "lorazepam", "diazepam", "clonazepam", "temazepam",
                        "oxazepam", "chlordiazepoxide", "midazolam", "triazolam"],
    "buprenorphine":   ["buprenorphine"],
    "methadone":       ["methadone"],
    "naltrexone":      ["naltrexone"],
    "naloxone":        ["naloxone"],
}


def get_mar_name(row):
    """Fallback GENERIC → NAME."""
    for col in ["MAR_MED_GENERIC_NAME", "MAR_MED_NAME"]:
        v = row.get(col)
        if pd.notna(v) and str(v).strip():
            return str(v).strip()
    return ""


def clean_medication_admin(qc: QCLog, raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    qc("\n========== STEP 5: MedicationAdmin ==========")
    mappings = _mappings_dir(clean_dir)

    mar = pd.read_csv(raw_dir / "RID456_MedicationAdmin.csv")
    qc(f"Raw shape: {mar.shape}")
    mar["PATID"] = normalize_patid(mar["PATID"])

    mar["admin_time"] = pd.to_datetime(mar["MAR_ADMIN_TIME"], errors="coerce")
    qc(f"MAR_ADMIN_TIME parse failures: {mar['admin_time'].isna().sum()}")

    mar["is_true_admin"] = mar["MAR_ACTION"].isin(TRUE_ADMIN_ACTIONS)
    qc(f"Rows with is_true_admin=True: {mar['is_true_admin'].sum()} / {len(mar)} "
       f"({mar['is_true_admin'].mean()*100:.1f}%)")
    qc(f"MAR_ACTION distribution:\n{mar.groupby('MAR_ACTION')['is_true_admin'].first().to_string()}")

    med_map_rows = []
    for action in sorted(mar["MAR_ACTION"].unique()):
        med_map_rows.append({
            "entry_type": "MAR_ACTION",
            "value": action,
            "is_true_admin": action in TRUE_ADMIN_ACTIONS
        })
    for cls, examples in MED_CLASS_KEYWORDS.items():
        for ex in examples:
            med_map_rows.append({"entry_type": "med_class_keyword", "value": ex, "is_true_admin": None,
                                 "med_class": cls})
    pd.DataFrame(med_map_rows).to_csv(mappings / "medication_mapping.csv", index=False)

    mar["med_name_raw"] = mar.apply(get_mar_name, axis=1)
    mar["med_name_normalized"] = mar["med_name_raw"].apply(strip_salt_suffixes)
    mar["med_class"] = mar["med_name_normalized"].apply(assign_med_class)
    qc(f"MAR med_class (top classes): {mar['med_class'].value_counts().head(8).to_dict()}")

    mar_out = mar[[
        "PATID", "PATENCCSNID", "ADMISSION_DATE",
        "admin_time", "MAR_ACTION", "is_true_admin",
        "MAR_MED_NAME", "med_name_normalized", "med_class",
        "DEPARTMENT",
    ]].copy()
    mar_out.to_csv(clean_dir / "medication_admin_clean.csv", index=False)
    qc(f"Saved medication_admin_clean.csv — {mar_out.shape}")
    return mar_out


# =============================================================================
# Step 6: encounter_index_time.csv (earliest note date of service per CSN)
# =============================================================================

DROP_NOTE_COLS = ["NOTE_AMBULATORY", "NOTE_PURPOSE", "AUTHOR_NAME", "AUTHOR_SPECIALTY"]


def build_enc_index(grp):
    """Earliest DOS, fallback to earliest created date; plus note count / types."""
    earliest_dos = grp["note_dos"].dropna().min()
    earliest_created = grp["note_created"].dropna().min()
    if pd.notna(earliest_dos):
        idx_time = earliest_dos
        idx_src = "NOTE_DATE_OF_SERVICE"
    elif pd.notna(earliest_created):
        idx_time = earliest_created
        idx_src = "NOTE_CREATED_DATE"
    else:
        idx_time = pd.NaT
        idx_src = "MISSING"
    note_types = ",".join(sorted(grp["NOTE_TYPE2"].dropna().unique()))
    return pd.Series({
        "index_time": idx_time,
        "index_time_source": idx_src,
        "n_notes": len(grp),
        "note_types": note_types,
    })


def build_encounter_index_time(qc: QCLog, enc_out: pd.DataFrame, raw_dir: Path = RAW_DIR,
                               clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    """``enc_out`` is the in-memory output of clean_encounters()."""
    qc("\n========== STEP 6: Notes / encounter_index_time ==========")

    notes = pd.read_csv(raw_dir / "RID456_Notes.csv")
    notes["PATID"] = normalize_patid(notes["PATID"])
    notes["note_dos"] = pd.to_datetime(notes["NOTE_DATE_OF_SERVICE"], errors="coerce")
    notes["note_created"] = pd.to_datetime(notes["NOTE_CREATED_DATE"], errors="coerce")
    notes["PATENCCSNID"] = notes["PATENCCSNID"].astype("Int64").astype(str)

    notes = notes.drop(columns=[c for c in DROP_NOTE_COLS if c in notes.columns])
    qc(f"Dropped uninformative note columns: {DROP_NOTE_COLS}")

    enc_note_idx = notes.groupby(["PATID", "PATENCCSNID"]).apply(
        build_enc_index, include_groups=False
    ).reset_index()

    # Fallback: encounters with no notes → ENCOUNTER_DATE from encounters_clean
    enc_date_fallback = enc_out[["PATENCCSNID", "encounter_date"]].copy()
    enc_date_fallback["PATENCCSNID"] = enc_date_fallback["PATENCCSNID"].astype(str)

    enc_note_idx = enc_note_idx.merge(enc_date_fallback, on="PATENCCSNID", how="left")
    no_notes_mask = enc_note_idx["index_time"].isna()
    enc_note_idx.loc[no_notes_mask, "index_time"] = enc_note_idx.loc[no_notes_mask, "encounter_date"]
    enc_note_idx.loc[no_notes_mask, "index_time_source"] = "ENCOUNTER_DATE_FALLBACK"
    enc_note_idx = enc_note_idx.drop(columns=["encounter_date"])

    qc(f"encounter_index_time: {len(enc_note_idx)} rows")
    qc(f"index_time_source: {enc_note_idx['index_time_source'].value_counts().to_dict()}")
    qc(f"index_time null remaining: {enc_note_idx['index_time'].isna().sum()}")

    enc_note_idx.to_csv(clean_dir / "encounter_index_time.csv", index=False)
    qc(f"Saved encounter_index_time.csv — {enc_note_idx.shape}")
    return enc_note_idx


CLEAN_OUTPUTS = [
    "demographics_clean.csv",
    "encounters_clean.csv",
    "encounter_diagnoses_clean.csv",
    "current_meds_clean.csv",
    "medication_admin_clean.csv",
    "encounter_index_time.csv",
]


def qc_summary(qc: QCLog, clean_dir: Path = CLEAN_DIR) -> None:
    """Report output shapes and write mappings/preprocessing_qc_log.txt."""
    qc("\n========== QC SUMMARY ==========")
    for f in CLEAN_OUTPUTS:
        fp = clean_dir / f
        if fp.exists():
            df_tmp = pd.read_csv(fp)
            qc(f"  {f}: {df_tmp.shape[0]} rows x {df_tmp.shape[1]} cols")
    qc.save(_mappings_dir(clean_dir) / "preprocessing_qc_log.txt")


# =============================================================================
# Clinical notes text cleaning -> notes_cleaned.csv
# =============================================================================

def clean_notes(raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    """Normalize whitespace and merge notes sharing PATID/CSN/date/note type."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    df_notes = pd.read_csv(str(raw_dir / "RID456_Notes.csv"))

    selected_columns = ["PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_FULL_TEXT", "NOTE_TYPE2"]
    df_notes = df_notes[selected_columns].copy()
    df_notes["PATID"] = df_notes["PATID"].astype(str).str.replace("^Z", "", regex=True)
    df_notes["PATENCCSNID"] = df_notes["PATENCCSNID"].fillna(0).astype(int).astype(str)
    df_notes["NOTE_ENC_DATE"] = pd.to_datetime(df_notes["NOTE_ENC_DATE"], errors="coerce")

    df_clean = df_notes[df_notes["NOTE_FULL_TEXT"].notna()].copy()
    df_clean["NOTE_FULL_TEXT_CLEAN"] = df_clean["NOTE_FULL_TEXT"].str.strip()
    df_clean["NOTE_FULL_TEXT_CLEAN"] = df_clean["NOTE_FULL_TEXT_CLEAN"].str.replace("\r\n", "\n", regex=False)
    df_clean["NOTE_FULL_TEXT_CLEAN"] = df_clean["NOTE_FULL_TEXT_CLEAN"].str.replace("\r", "\n", regex=False)
    # Keep at most two consecutive newlines, collapse repeated spaces.
    df_clean["NOTE_FULL_TEXT_CLEAN"] = df_clean["NOTE_FULL_TEXT_CLEAN"].apply(
        lambda x: re.sub(r"\n\s*\n\s*\n+", "\n\n", x) if pd.notna(x) else x
    )
    df_clean["NOTE_FULL_TEXT_CLEAN"] = df_clean["NOTE_FULL_TEXT_CLEAN"].apply(
        lambda x: re.sub(r" +", " ", x) if pd.notna(x) else x
    )

    print(f"Records before merging: {len(df_clean)}")
    grouping_cols = ["PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_TYPE2"]
    df_merged = df_clean.groupby(grouping_cols, as_index=False).agg({
        "NOTE_FULL_TEXT_CLEAN": lambda x: "\n\n".join(x.dropna())
    })
    print(f"Records after merging: {len(df_merged)}")

    output_file = clean_dir / "notes_cleaned.csv"
    df_merged.to_csv(str(output_file), index=False)
    print(f"Output saved to: {output_file} ({len(df_merged)} records)")
    return df_merged


# =============================================================================
# Ground truth: hierarchical annotation -> flat four-class label
# =============================================================================

GT_SOURCE_COLUMNS = [
    "GT1_Text_Opioid_Related",
    "GT1_Text_Opioid_Overdose",
    "GT1_Text_Opioid_Intentionality",
]

GT_CLASS_MAP = {
    ("No", None, None): "non_related",
    ("Yes", "No", None): "related_no_overdose",
    ("Yes", "Yes", "Unintentional/likely unintentional"): "overdose_unintentional",
    ("Yes", "Yes", "Intentional/likely intentional"): "overdose_intentional",
}


def build_flat_ground_truth(df: pd.DataFrame) -> pd.DataFrame:
    """Map hierarchical annotations to one mutually exclusive class per encounter."""
    if df["CSN"].isna().any() or df["CSN"].duplicated().any():
        raise ValueError("CSN must be non-null and unique")

    source = df[GT_SOURCE_COLUMNS].astype("string")
    combinations = list(source.itertuples(index=False, name=None))
    labels = pd.Series(
        [GT_CLASS_MAP.get(tuple(None if pd.isna(value) else value for value in row))
         for row in combinations],
        index=df.index,
        dtype="string",
    )

    unsure_mask = source["GT1_Text_Opioid_Related"].eq("Unsure")
    invalid_mask = labels.isna() & ~unsure_mask
    if invalid_mask.any():
        invalid = df.loc[invalid_mask, ["CSN", *GT_SOURCE_COLUMNS]]
        raise ValueError(f"Invalid hierarchical label combinations:\n{invalid.to_string(index=False)}")

    result = df.loc[~unsure_mask, ["MRN", "CSN"]].copy()
    result["multiclass_label"] = labels.loc[~unsure_mask]
    if result["multiclass_label"].isna().any():
        raise ValueError("Every retained encounter must have exactly one multiclass label")
    return result


def convert_ground_truth(gt_dir: Path = GROUND_TRUTH_DIR) -> pd.DataFrame:
    """HEAL_ground_truth.csv -> ground_truth_labels.{csv,parquet}."""
    df = pd.read_csv(gt_dir / "HEAL_ground_truth.csv")
    ground_truth = build_flat_ground_truth(df)
    ground_truth.to_csv(gt_dir / "ground_truth_labels.csv", index=False)
    ground_truth.to_parquet(gt_dir / "ground_truth_labels.parquet", index=False, engine="pyarrow")
    print(f"Source rows: {len(df)}")
    print(f"Excluded uncertain rows: {len(df) - len(ground_truth)}")
    return ground_truth
