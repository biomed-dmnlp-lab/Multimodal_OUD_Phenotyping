#!/usr/bin/env bash
# Launch the multiclass multimodal fusion training in the background.
#   Example:  bash scripts/models/multimodal_fusion/run_multiclass_fusion.sh --xgb-device cuda
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../utils/_bg.sh"

PYTHON_BIN="${PYTHON_BIN:-python}"
bg_launch multiclass_fusion "${PYTHON_BIN}" \
    "${HERE}/05_train_multiclass_multimodal_fusion.py" \
    "$@"
