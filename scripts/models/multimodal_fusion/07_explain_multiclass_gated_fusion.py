"""Hierarchical (Owen) SHAP for the flat four-class M4 gated-fusion model (05 results)."""

from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multiclass_fusion_explain import run


if __name__ == "__main__":
    run(PROJECT_ROOT)
