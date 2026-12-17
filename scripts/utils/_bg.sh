#!/usr/bin/env bash
# Shared background launcher for OUD_multimodal training scripts.
#
# Usage (from within a wrapper .sh):
#   source "$(dirname "${BASH_SOURCE[0]}")/../../utils/_bg.sh"
#   bg_launch <job-name> <python-executable> <script.py> [args...]
#
# What it does:
#   - Redirects stdout+stderr to logs/<job-name>-<UTC-timestamp>.log
#   - Writes PID to logs/<job-name>.pid
#   - Detaches via nohup + setsid so the process survives SSH exit
#   - Prints tail-follow and stop-command hints
#
# Convention: run wrapper .sh from the repo root, i.e. `bash scripts/models/run_*.sh`.

set -euo pipefail

# Resolve repo root: two directories up from this file (scripts/utils/_bg.sh -> repo root).
_BG_HELPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BG_REPO_ROOT="$(cd "${_BG_HELPER_DIR}/../.." && pwd)"
BG_LOG_DIR="${BG_LOG_DIR:-${BG_REPO_ROOT}/logs}"
mkdir -p "${BG_LOG_DIR}"

bg_launch() {
    local job_name="$1"; shift
    local python_bin="$1"; shift
    if [[ -z "${job_name}" || -z "${python_bin}" || $# -lt 1 ]]; then
        echo "bg_launch: expected <job-name> <python> <script.py> [args...]" >&2
        return 2
    fi

    local timestamp
    timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
    local log_file="${BG_LOG_DIR}/${job_name}-${timestamp}.log"
    local pid_file="${BG_LOG_DIR}/${job_name}.pid"
    local latest_link="${BG_LOG_DIR}/${job_name}-latest.log"

    # Refuse to launch if an existing PID file points to a live process.
    if [[ -f "${pid_file}" ]]; then
        local old_pid
        old_pid="$(cat "${pid_file}" 2>/dev/null || true)"
        if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
            echo "bg_launch: job '${job_name}' already running (PID ${old_pid})." >&2
            echo "  Stop it first:  kill ${old_pid}" >&2
            return 1
        fi
    fi

    (
        cd "${BG_REPO_ROOT}"
        # setsid: new session so nohup survives; sh -c: keep exit status simple.
        # Unbuffered stdout via PYTHONUNBUFFERED so `tail -f` shows live progress.
        PYTHONUNBUFFERED=1 nohup setsid "${python_bin}" -u "$@" \
            >"${log_file}" 2>&1 </dev/null &
        echo $! >"${pid_file}"
    )

    ln -sf "${log_file}" "${latest_link}"
    local pid
    pid="$(cat "${pid_file}")"
    cat <<EOF
[bg_launch] Started job '${job_name}'
  PID:    ${pid}
  Log:    ${log_file}
  Latest: ${latest_link}
  Tail:   tail -f '${latest_link}'
  Stop:   kill ${pid}   # or: kill \$(cat '${pid_file}')
EOF
}
