"""Apply inclusion/exclusion criteria to produce the analysis-ready cohort.

Reads the full encounter-level matrices produced by assemble_design_matrix.py
(765 rows) and applies the following filters sequentially:

    Inclusion criteria
    ------------------
    IC1  Has a valid GT1 label (GT1_Opioid_Related_Binary is not NaN)
    IC2  Age at index >= 18 years

    Exclusion criteria (applied as NOT meeting inclusion)
    ------------------
    XC1  No GT1 label  → rows with GT1_Opioid_Related_Binary = NaN
    XC2  Pediatric / neonatal encounter  → age_at_index < 18

CONSORT-style counts are printed to stdout and saved to
    data/processed/feature/structured/cohort_filter_report.txt

Outputs (same directory as input):
    X_structured_encounter_analysis.parquet / .csv   — features (no labels)
    encounter_metadata_analysis.parquet / .csv       — metadata + labels

The train/val/test split in encounter_metadata_analysis reflects the
ORIGINAL split computed on the full 765-row cohort (PATID-level, random_state=42).
Do NOT re-split after filtering; re-splitting would change the random assignment.
"""

import pandas as pd

from .utils import FEAT_DIR, save_block


# ─────────────────────────────────────────────────────────────────────────────
# Inclusion / exclusion parameters — change only here
# ─────────────────────────────────────────────────────────────────────────────
MIN_AGE = 18          # IC2: minimum age at index time (inclusive)


def apply_cohort_filter() -> None:
    # ── Load full assembled matrices ──────────────────────────────────────────
    X_full   = pd.read_parquet(FEAT_DIR / "X_structured_encounter.parquet")
    meta_full = pd.read_parquet(FEAT_DIR / "encounter_metadata.parquet")

    n_start = len(meta_full)
    print("=" * 60)
    print("  Cohort inclusion / exclusion filter")
    print("=" * 60)
    print(f"\n  Starting cohort: {n_start} encounters")

    log_lines = [
        "Cohort Inclusion / Exclusion Filter",
        "=" * 60,
        f"Starting cohort:  {n_start} encounters",
        "",
    ]

    # ── XC1: exclude encounters with no GT1 label ─────────────────────────────
    mask_no_label = meta_full["GT1_Opioid_Related_Binary"].isna()
    n_xc1 = mask_no_label.sum()
    after_xc1 = meta_full[~mask_no_label]

    print(f"\n  [XC1] No GT1 label (NaN): {n_xc1} excluded")
    print(f"        Remaining: {len(after_xc1)}")
    log_lines += [
        f"[XC1] Missing GT1 label: -{n_xc1} excluded",
        f"      Remaining after XC1: {len(after_xc1)}",
        "",
    ]

    # ── XC2: exclude pediatric / neonatal encounters (age < MIN_AGE) ──────────
    # Note: age_at_index was filled with training median (41.0) for the 1 row
    # with missing DOB; re-read the raw value from the feature matrix.
    age_series = X_full.set_index("PATENCCSNID")["age_at_index"]
    after_xc1_csns = after_xc1["PATENCCSNID"]
    ages_after_xc1 = age_series.reindex(after_xc1_csns.values)
    mask_underage = ages_after_xc1 < MIN_AGE

    n_xc2 = int(mask_underage.sum())
    kept_csns = after_xc1_csns[~mask_underage.values].values

    print(f"\n  [XC2] age_at_index < {MIN_AGE}: {n_xc2} excluded")
    print(f"        Remaining: {len(kept_csns)}")
    log_lines += [
        f"[XC2] Age at index < {MIN_AGE}: -{n_xc2} excluded",
        f"      Remaining after XC2: {len(kept_csns)}",
        "",
    ]

    # ── Final analysis cohort ─────────────────────────────────────────────────
    meta_analysis = meta_full[meta_full["PATENCCSNID"].isin(kept_csns)].copy()
    X_analysis    = X_full[X_full["PATENCCSNID"].isin(kept_csns)].copy()
    n_final = len(meta_analysis)

    print(f"\n  Final analysis cohort: {n_final} encounters")

    # Label distribution
    gt_counts = meta_analysis["GT1_Opioid_Related_Binary"].value_counts().sort_index()
    print(f"  Label distribution (GT1):")
    for val, cnt in gt_counts.items():
        pct = 100 * cnt / n_final
        print(f"    {int(val)} → {cnt} ({pct:.1f}%)")

    # Split distribution
    split_counts = meta_analysis["split"].value_counts().to_dict()
    print(f"  Split distribution: {split_counts}")

    log_lines += [
        "─" * 60,
        f"Final analysis cohort: {n_final} encounters",
        "",
        "Label distribution (GT1):",
    ]
    for val, cnt in gt_counts.items():
        pct = 100 * cnt / n_final
        log_lines.append(f"  GT1={int(val)}: {cnt} ({pct:.1f}%)")
    log_lines += [
        "",
        f"Split distribution: {split_counts}",
        "",
        "─" * 60,
        "Exclusion summary:",
        f"  Total excluded:    {n_start - n_final}",
        f"    XC1 (no label):  {n_xc1}",
        f"    XC2 (age < {MIN_AGE}): {n_xc2}",
        f"  Final N:           {n_final}",
    ]

    # ── Save outputs ──────────────────────────────────────────────────────────
    print()
    save_block(X_analysis,    "X_structured_encounter_analysis")
    save_block(meta_analysis, "encounter_metadata_analysis")

    report_path = FEAT_DIR / "cohort_filter_report.txt"
    report_path.write_text("\n".join(log_lines) + "\n")
    print(f"  [saved] cohort_filter_report.txt")
    print("\n  Done.")
