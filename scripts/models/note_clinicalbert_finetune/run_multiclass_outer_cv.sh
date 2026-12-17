#!/usr/bin/env bash
# Launch the leakage-free 5-fold multiclass ClinicalBERT outer-CV pipeline in the background.
#   Example:  bash scripts/models/note_clinicalbert_finetune/run_multiclass_outer_cv.sh --xgb-device cuda
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../utils/_bg.sh"

PYTHON_BIN="${PYTHON_BIN:-python}"
bg_launch clinicalbert_multiclass_outer_cv "${PYTHON_BIN}" \
    "${HERE}/run_multiclass_outer_cv.py" \
    "$@"
