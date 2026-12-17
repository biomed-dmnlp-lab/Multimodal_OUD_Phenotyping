#!/usr/bin/env bash
# Launch the multilabel (S1/S2/S3) structured-feature baseline in the background.
# Extra args are forwarded to the Python script.
#   Example:  bash scripts/models/structured_features/run_multilabel_baseline.sh --xgb-device cuda
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../utils/_bg.sh"

PYTHON_BIN="${PYTHON_BIN:-python}"
bg_launch structured_multilabel_baseline "${PYTHON_BIN}" \
    "${HERE}/02_train_multilabel_structured_baseline.py" \
    "$@"
