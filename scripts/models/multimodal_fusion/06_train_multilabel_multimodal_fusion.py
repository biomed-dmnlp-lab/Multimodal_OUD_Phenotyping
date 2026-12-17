"""Train and evaluate hierarchical multilabel fusion models M0 through M4."""
from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal_experiment import run


if __name__ == "__main__":
    run("multilabel", PROJECT_ROOT)