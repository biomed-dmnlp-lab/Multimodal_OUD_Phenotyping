#!/usr/bin/env bash
# Show progress of the nested text re-cross-fit workers.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT="${PROJECT_ROOT}/data/processed/feature/note_embedding/nested_text_crossfit"
LOG_DIR="${PROJECT_ROOT}/logs/09_multimodal_fusion_benchmark"
echo "completed pairs: $(grep -l '"complete": true' ${ROOT}/outer_*/inner_*/pair_state.json 2>/dev/null | wc -l)/15"
for l in ${ROOT}/outer_*/inner_*/worker.lock; do
    [ -f "$l" ] && echo "running: ${l#${ROOT}/} pid $(cat "$l")"
done
if [ -f "${LOG_DIR}/01_nested_workers.pid" ]; then
    for p in $(cat "${LOG_DIR}/01_nested_workers.pid"); do
        if kill -0 "$p" 2>/dev/null; then echo "worker pid $p alive"; else echo "worker pid $p exited"; fi
    done
fi
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
