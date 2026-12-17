"""Steps 3/4: zero-shot four-class scoring of the frozen encounter input with one LLM.

encounter -> note-boundary windows (only if text exceeds the model budget)
          -> A/B/C/D next-token logits per window -> softmax over the 4 letters
          -> mean pooling across windows -> encounter-level normalized class scores.

Run in the `heal-llm` env:
    python 02_run_zero_shot.py --model mistral
    python 02_run_zero_shot.py --model gpt_oss [--context-limit 65536]
    python 02_run_zero_shot.py --model mistral --plan-only     # tokenize + pack, no GPU
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_zero_shot import (  # noqa: E402
    GPT_OSS_FROZEN_DATE,
    GPT_OSS_REASONING_EFFORT,
    LETTERS,
    MODEL_SPECS,
    NOTE_SEPARATOR,
    PROMPT_PATH,
    SAFETY_MARGIN,
    TEXT_PLACEHOLDER,
    PromptFormatter,
    build_engine,
    load_prompt_template,
    load_tokenizer,
    pack_note_windows,
    score_prompts,
    sha256_file,
    softmax,
    text_budget,
)

CLASS_ORDER = (
    "non_related",
    "related_no_overdose",
    "overdose_unintentional",
    "overdose_intentional",
)
SCORE_COLUMNS = [f"score_{label}" for label in CLASS_ORDER]
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "llm_zero_shot"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "08_multiclass_zero_shot_llm"


def parse_args():
    parser = argparse.ArgumentParser(description="Zero-shot LLM four-class scoring")
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--context-limit", type=int, default=0,
                        help="Runnable context C_m (default: model specification)")
    parser.add_argument("--input", type=str, default=str(INPUT_DIR / "llm_encounter_inputs.parquet"))
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--limit", type=int, default=0,
                        help="Smoke test on the first N encounters (written to <results>/smoke)")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=32,
                        help="Windows scored per checkpoint flush")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def verify_frozen_input(input_path: Path, frame: pd.DataFrame) -> dict:
    manifest_path = input_path.parent / "llm_encounter_inputs_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if sha256_file(input_path) != manifest["file_sha256"]:
        raise RuntimeError(f"{input_path} does not match its frozen manifest")
    if len(frame) != manifest["n_encounters"]:
        raise RuntimeError("Encounter count differs from frozen manifest")
    return manifest


def build_window_plan(frame, formatter, budget):
    rows = []
    for record in frame.itertuples(index=False):
        blocks = list(record.note_blocks)
        if NOTE_SEPARATOR.join(blocks) != record.encounter_text:
            raise RuntimeError(f"note_blocks do not reproduce encounter_text for {record.PATENCCSNID}")
        windows = pack_note_windows(blocks, formatter.count_text_tokens, budget)
        if sorted(i for window in windows for i in window) != list(range(len(blocks))):
            raise RuntimeError("Window packing lost or duplicated notes")
        input_tokens = formatter.count_text_tokens(record.encounter_text)
        for window_id, window in enumerate(windows):
            rows.append({
                "PATENCCSNID": record.PATENCCSNID,
                "window_id": window_id,
                "n_windows": len(windows),
                "note_start": window[0] + 1,
                "note_end": window[-1] + 1,
                "n_notes": len(window),
                "input_tokens": input_tokens,
                "window_text": NOTE_SEPARATOR.join(blocks[i] for i in window),
            })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    spec = MODEL_SPECS[args.model]
    context_limit = args.context_limit or spec["context_limit"]
    if context_limit > spec["context_limit"]:
        raise ValueError(f"--context-limit exceeds the model specification ({spec['context_limit']})")

    input_path = Path(args.input).resolve()
    frame = pd.read_parquet(input_path)
    manifest = verify_frozen_input(input_path, frame)
    if args.limit > 0:
        frame = frame.iloc[: args.limit].copy()

    results_dir = Path(args.results_dir)
    if args.limit > 0:
        results_dir = results_dir / "smoke"
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = results_dir / args.model

    prompt_template = load_prompt_template()
    tokenizer = load_tokenizer(args.model)
    formatter = PromptFormatter(args.model, tokenizer, prompt_template)
    budget = text_budget(context_limit, formatter.overhead_tokens)
    Path(f"{prefix}_rendered_prompt_template.txt").write_text(formatter.render(TEXT_PLACEHOLDER))

    started = time.time()
    plan = build_window_plan(frame, formatter, budget)
    plan["prompt_ids"] = [formatter.encode(text) for text in plan["window_text"]]
    plan["n_tokens"] = plan["prompt_ids"].map(len)
    if (plan["n_tokens"] > context_limit - 1).any():
        raise RuntimeError("A formatted window exceeds the runnable context")
    plan.drop(columns=["window_text", "prompt_ids"]).to_csv(f"{prefix}_window_plan.csv", index=False)

    per_encounter = plan.groupby("PATENCCSNID")["n_windows"].first()
    plan_summary = {
        "context_limit": context_limit,
        "prompt_overhead_tokens": formatter.overhead_tokens,
        "safety_margin": SAFETY_MARGIN,
        "text_budget": budget,
        "n_encounters": int(len(per_encounter)),
        "n_windows_total": int(len(plan)),
        "n_encounters_multi_window": int((per_encounter > 1).sum()),
        "n_windows_distribution": {int(k): int(v) for k, v in per_encounter.value_counts().sort_index().items()},
        "max_window_tokens": int(plan["n_tokens"].max()),
        "input_tokens_p50": float(plan.groupby("PATENCCSNID")["input_tokens"].first().median()),
        "input_tokens_max": int(plan["input_tokens"].max()),
        "planning_seconds": round(time.time() - started, 1),
    }
    print(json.dumps(plan_summary, indent=2))
    if args.plan_only:
        return

    import vllm

    llm = build_engine(
        args.model, context_limit, args.gpu_memory_utilization, args.max_num_seqs, args.seed,
    )

    partial_path = Path(f"{prefix}_window_scores.partial.csv")
    done = pd.read_csv(partial_path, dtype={"PATENCCSNID": str}) if partial_path.exists() else pd.DataFrame()
    if not done.empty:
        check = done.merge(plan, on=["PATENCCSNID", "window_id"], how="left", suffixes=("", "_plan"))
        if (check["n_tokens"] != check["n_tokens_plan"]).any():
            raise RuntimeError(f"{partial_path} does not match the current window plan; remove it to restart")
    done_keys = set(zip(done.get("PATENCCSNID", []), done.get("window_id", [])))
    todo = plan[[key not in done_keys for key in zip(plan["PATENCCSNID"], plan["window_id"])]]
    # Short windows first so early failures surface fast; order does not affect scores.
    todo = todo.sort_values("n_tokens", kind="stable")
    print(f"Windows already scored: {len(done_keys)}; remaining: {len(todo)}")

    inference_started = time.time()
    for start in range(0, len(todo), args.checkpoint_every):
        batch = todo.iloc[start : start + args.checkpoint_every]
        logits = score_prompts(llm, batch["prompt_ids"].tolist(), spec["answer_token_ids"])
        scores = softmax(logits)
        out = batch[["PATENCCSNID", "window_id", "n_notes", "n_tokens"]].copy()
        out.insert(1, "model", args.model)
        for j, letter in enumerate(LETTERS):
            out[f"logit_{letter}"] = logits[:, j]
        for j, letter in enumerate(LETTERS):
            out[f"score_{letter}"] = scores[:, j]
        out.to_csv(partial_path, mode="a", header=not partial_path.exists(), index=False)
        print(f"[{datetime.now(timezone.utc):%H:%M:%S}] scored {start + len(batch)}/{len(todo)} windows")
    inference_seconds = time.time() - inference_started

    windows = pd.read_csv(partial_path, dtype={"PATENCCSNID": str})
    windows = plan[["PATENCCSNID", "window_id", "note_start", "note_end"]].merge(
        windows, on=["PATENCCSNID", "window_id"], how="left", validate="one_to_one",
    )
    if windows[[f"score_{letter}" for letter in LETTERS]].isna().any().any():
        raise RuntimeError("Some windows were not scored")
    windows = windows.sort_values(["PATENCCSNID", "window_id"]).reset_index(drop=True)
    window_columns = [
        "PATENCCSNID", "model", "window_id", "note_start", "note_end", "n_notes", "n_tokens",
        *[f"logit_{letter}" for letter in LETTERS], *[f"score_{letter}" for letter in LETTERS],
    ]
    windows[window_columns].to_csv(f"{prefix}_window_scores.csv", index=False)

    pooled = windows.groupby("PATENCCSNID")[[f"score_{letter}" for letter in LETTERS]].mean()
    pooled.columns = SCORE_COLUMNS
    window_stats = windows.groupby("PATENCCSNID").agg(
        n_windows=("window_id", "size"), max_window_tokens=("n_tokens", "max"),
    )
    input_tokens = plan.groupby("PATENCCSNID")["input_tokens"].first()
    predictions = (
        frame[["PATENCCSNID", "PATID", "true_class", "selected_note_count"]]
        .rename(columns={"selected_note_count": "n_input_notes"})
        .set_index("PATENCCSNID")
        .join(pooled, how="left")
        .join(input_tokens)
        .join(window_stats)
        .reset_index()
    )
    if predictions[SCORE_COLUMNS].isna().any().any():
        raise RuntimeError("Missing pooled scores")
    predictions["predicted_class"] = np.asarray(CLASS_ORDER)[predictions[SCORE_COLUMNS].to_numpy().argmax(axis=1)]
    predictions = predictions[[
        "PATENCCSNID", "PATID", "true_class", *SCORE_COLUMNS, "predicted_class",
        "n_input_notes", "input_tokens", "n_windows", "max_window_tokens",
    ]]
    predictions.to_csv(f"{prefix}_zero_shot_predictions.csv", index=False)
    partial_path.unlink()

    summary = {
        "model": args.model,
        "display_name": spec["display_name"],
        "model_path": str(spec["path"].relative_to(PROJECT_ROOT)),
        "adaptation": "zero-shot",
        "backend": f"vllm {vllm.__version__}",
        "decoding": "single next-token step; raw logits of A/B/C/D, softmax over the 4 letters",
        "answer_token_ids": dict(zip(LETTERS, spec["answer_token_ids"])),
        "window_pooling": "mean of window-level normalized class scores",
        "class_order": list(CLASS_ORDER),
        "letters": dict(zip(LETTERS, CLASS_ORDER)),
        "prompt_file": str(PROMPT_PATH.relative_to(PROJECT_ROOT)),
        "prompt_sha256": sha256_file(PROMPT_PATH),
        "input_file": str(input_path.relative_to(PROJECT_ROOT)),
        "input_file_sha256": manifest["file_sha256"],
        "input_content_sha256": manifest["content_sha256"],
        "gpt_oss_harmony": (
            {
                "reasoning_effort": GPT_OSS_REASONING_EFFORT,
                "frozen_date": GPT_OSS_FROZEN_DATE,
                "final_channel_prefilled": True,
            }
            if args.model == "gpt_oss" else None
        ),
        "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "smoke_limit": args.limit or None,
        **plan_summary,
        "inference_seconds": round(inference_seconds, 1),
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(f"{prefix}_run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
