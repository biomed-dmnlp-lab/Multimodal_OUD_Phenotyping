#!/usr/bin/env bash
# Launch N detached workers that share the nested text re-cross-fit queue (per-pair locks).
# Usage: bash scripts/models/multimodal_fusion_benchmark/run_nested_parallel.sh [N_WORKERS=3]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$(cd "${HERE}/../../.." && pwd)/logs/09_multimodal_fusion_benchmark"
mkdir -p "${LOG_DIR}"
N="${1:-3}"
PY="${PYTHON_BIN:-python}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
cd "${HERE}"
for i in $(seq 1 "${N}"); do
    LOG="${LOG_DIR}/01_nested_worker${i}-${TS}.log"
    setsid nohup "${PY}" -u 01_nested_text_crossfit.py > "${LOG}" 2>&1 < /dev/null &
    echo "worker ${i}: pid $! log ${LOG}"
    echo $! >> "${LOG_DIR}/01_nested_workers.pid"
    sleep 20  # stagger start so workers lock different pairs
done
