"""Structured EHR feature blocks (B1-B5) -> 74-feature encounter design matrix."""
from .build_block1_demographics import build_block1
from .build_block2_utilization import build_block2
from .build_block3_diagnoses import build_block3
from .build_block4_medications import build_block4_cm, build_block4_mar
from .build_block5_icd_opioid import build_block5
from .assemble_design_matrix import assemble
from .apply_cohort_filter import apply_cohort_filter

__all__ = [
    "build_block1", "build_block2", "build_block3", "build_block4_cm",
    "build_block4_mar", "build_block5", "assemble", "apply_cohort_filter",
]
