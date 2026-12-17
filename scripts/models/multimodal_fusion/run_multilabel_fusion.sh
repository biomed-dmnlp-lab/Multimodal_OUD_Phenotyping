#!/usr/bin/env bash
# Launch the multilabel (hierarchical) multimodal fusion training in the background.
#   Example:  bash scripts/models/multimodal_fusion/run_multilabel_fusion.sh --xgb-device cuda
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../utils/_bg.sh"

PYTHON_BIN="${PYTHON_BIN:-python}"
bg_launch multilabel_fusion "${PYTHON_BIN}" \
    "${HERE}/06_train_multilabel_multimodal_fusion.py" \
    "$@"
