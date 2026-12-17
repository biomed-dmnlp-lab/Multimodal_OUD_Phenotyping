#!/usr/bin/env bash
# Launch zero-shot LLM scoring in the background (heal-llm env).
#   Example:  bash scripts/models/note_llm_zero_shot/run_zero_shot.sh mistral
#             bash scripts/models/note_llm_zero_shot/run_zero_shot.sh gpt_oss --context-limit 131072
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../utils/_bg.sh"

MODEL="${1:?usage: run_zero_shot.sh <mistral|gpt_oss> [args...]}"; shift
PYTHON_BIN="${PYTHON_BIN:-python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
bg_launch "zero_shot_${MODEL}" "${PYTHON_BIN}" \
    "${HERE}/02_run_zero_shot.py" --model "${MODEL}" \
    "$@"
