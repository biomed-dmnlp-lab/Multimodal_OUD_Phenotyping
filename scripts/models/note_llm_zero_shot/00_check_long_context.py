"""Step 0: long-context feasibility on the local GPU with synthetic (non-clinical) input.

Builds formatted prompts whose clinical-text slot holds repeated synthetic filler,
scores them with the same A/B/C/D path as the real run, and records pass/fail,
latency and GPU memory per target length.

    python 00_check_long_context.py --model mistral --lengths 8192 32512
    python 00_check_long_context.py --model gpt_oss --lengths 8192 32768 65536 98304
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_zero_shot import (  # noqa: E402
    MODEL_SPECS,
    PromptFormatter,
    build_engine,
    load_prompt_template,
    load_tokenizer,
    score_prompts,
    softmax,
)

FILLER = "Synthetic placeholder sentence number {i} used only to occupy context length. "


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic long-context GPU check")
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--context-limit", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument(
        "--results-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "08_multiclass_zero_shot_llm" / "compute_check"),
    )
    return parser.parse_args()


def gpu_memory_mib() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip()


def synthetic_prompt_ids(formatter: PromptFormatter, target_tokens: int) -> list[int]:
    lo, hi = 0, max(1, target_tokens)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        text = "".join(FILLER.format(i=i) for i in range(mid))
        if len(formatter.encode(text)) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    return formatter.encode("".join(FILLER.format(i=i) for i in range(lo)))


def main():
    args = parse_args()
    spec = MODEL_SPECS[args.model]
    context_limit = args.context_limit or spec["context_limit"]
    lengths = sorted(args.lengths)
    if lengths[-1] >= context_limit:
        raise ValueError("Every target length must be below the context limit")

    formatter = PromptFormatter(args.model, load_tokenizer(args.model), load_prompt_template())
    prompts = {length: synthetic_prompt_ids(formatter, length) for length in lengths}

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    engine_started = time.time()
    try:
        llm = build_engine(args.model, context_limit, args.gpu_memory_utilization, 1, 0)
        engine_error = None
    except Exception as error:  # report rather than crash: this is the feasibility outcome
        llm, engine_error = None, f"{type(error).__name__}: {error}"
    engine_seconds = round(time.time() - engine_started, 1)
    print(f"engine init: {engine_seconds}s error={engine_error} gpu={gpu_memory_mib()}")

    for length in lengths:
        row = {
            "model": args.model,
            "context_limit": context_limit,
            "target_tokens": length,
            "actual_tokens": len(prompts[length]),
        }
        if llm is None:
            rows.append({**row, "status": "engine_failed", "error": engine_error})
            continue
        started = time.time()
        try:
            logits = score_prompts(llm, [prompts[length]], spec["answer_token_ids"], use_tqdm=False)
            row.update({
                "status": "pass",
                "seconds": round(time.time() - started, 2),
                "gpu_memory_used_total_mib": gpu_memory_mib(),
                "scores_ABCD": [round(x, 4) for x in softmax(logits)[0].tolist()],
            })
        except Exception as error:
            row.update({"status": "fail", "error": f"{type(error).__name__}: {error}"})
            rows.append(row)
            print(json.dumps(row))
            break
        rows.append(row)
        print(json.dumps(row))

    output = pd.DataFrame(rows)
    output.to_csv(results_dir / f"{args.model}_long_context_check.csv", index=False)
    (results_dir / f"{args.model}_long_context_check.json").write_text(json.dumps({
        "engine_init_seconds": engine_seconds,
        "engine_error": engine_error,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "results": rows,
    }, indent=2))
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
