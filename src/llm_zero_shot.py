"""Zero-shot LLM baselines: prompt formatting, note-boundary windowing, vLLM class scoring.

Shared by `scripts/models/note_llm_zero_shot/{00,02}_*.py`; runs in the `heal-llm` env.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = PROJECT_ROOT / "config" / "llm_zero_shot" / "prompt_v1.txt"
TEXT_PLACEHOLDER = "{TEXT}"
NOTE_SEPARATOR = "\n\n"
SAFETY_MARGIN = 256
LETTERS = ("A", "B", "C", "D")

# GPT-OSS harmony system header is otherwise non-deterministic (strftime_now).
GPT_OSS_FROZEN_DATE = "2026-10-03"
# No analysis channel is generated, so the lowest reasoning effort is declared.
GPT_OSS_REASONING_EFFORT = "low"
GPT_OSS_FINAL_PREFIX = "<|channel|>final<|message|>"

MODEL_SPECS = {
    "mistral": {
        "display_name": "Mistral-7B-Instruct-v0.2",
        "path": PROJECT_ROOT / "models" / "BASE_MISTRAL_7B_INSTRUCT_V0_2",
        "context_limit": 32768,
        "answer_tokens": ("\u2581A", "\u2581B", "\u2581C", "\u2581D"),
        "answer_token_ids": (330, 365, 334, 384),
    },
    "gpt_oss": {
        "display_name": "GPT-OSS-20B",
        "path": PROJECT_ROOT / "models" / "BASE_GPT_OSS_20B",
        "context_limit": 131072,
        "answer_tokens": ("A", "B", "C", "D"),
        "answer_token_ids": (32, 33, 34, 35),
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prompt_template(path: Path = PROMPT_PATH) -> str:
    template = Path(path).read_text().rstrip("\n")
    if template.count(TEXT_PLACEHOLDER) != 1:
        raise ValueError(f"Prompt must contain exactly one {TEXT_PLACEHOLDER} placeholder")
    return template


def load_tokenizer(model_key: str):
    from transformers import AutoTokenizer

    spec = MODEL_SPECS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(str(spec["path"]), local_files_only=True)
    tokenizer.model_max_length = 10**9
    ids = tokenizer.convert_tokens_to_ids(list(spec["answer_tokens"]))
    if tuple(ids) != spec["answer_token_ids"]:
        raise RuntimeError(f"{model_key}: answer token ids {ids} != {spec['answer_token_ids']}")
    return tokenizer


class PromptFormatter:
    """Wrap the frozen semantic prompt in the model's chat format (formatting layer only)."""

    def __init__(self, model_key: str, tokenizer, prompt_template: str):
        self.model_key = model_key
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.overhead_tokens = len(self.encode(""))

    def render(self, text: str) -> str:
        user_content = self.prompt_template.replace(TEXT_PLACEHOLDER, text)
        messages = [{"role": "user", "content": user_content}]
        if self.model_key == "mistral":
            return self.tokenizer.apply_chat_template(messages, tokenize=False)
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            reasoning_effort=GPT_OSS_REASONING_EFFORT,
        )
        rendered, n_dates = re.subn(
            r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {GPT_OSS_FROZEN_DATE}", rendered,
        )
        if n_dates != 1 or not rendered.endswith("<|start|>assistant"):
            raise RuntimeError("Unexpected GPT-OSS harmony rendering")
        return rendered + GPT_OSS_FINAL_PREFIX

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(self.render(text), add_special_tokens=False)["input_ids"]

    def count_text_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])


def text_budget(context_limit: int, overhead_tokens: int, margin: int = SAFETY_MARGIN) -> int:
    budget = context_limit - overhead_tokens - margin
    if budget <= 0:
        raise ValueError("Context limit too small for prompt overhead")
    return budget


def pack_note_windows(note_blocks, count_tokens, budget: int) -> list[list[int]]:
    """Greedy chronological packing at note boundaries; each note appears in exactly one window."""
    if count_tokens(NOTE_SEPARATOR.join(note_blocks)) <= budget:
        return [list(range(len(note_blocks)))]
    windows, current = [], []
    for index in range(len(note_blocks)):
        candidate = current + [index]
        if count_tokens(NOTE_SEPARATOR.join(note_blocks[i] for i in candidate)) <= budget:
            current = candidate
            continue
        if not current or count_tokens(note_blocks[index]) > budget:
            raise ValueError(f"Single note exceeds the text budget ({budget} tokens)")
        windows.append(current)
        current = [index]
    windows.append(current)
    return windows


def build_engine(
    model_key: str,
    context_limit: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    seed: int,
):
    from vllm import LLM

    path = str(MODEL_SPECS[model_key]["path"])
    return LLM(
        model=path,
        tokenizer=path,
        dtype="auto",
        max_model_len=context_limit,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        enforce_eager=True,
        seed=seed,
        logprobs_mode="processed_logits",
    )


def score_prompts(llm, prompt_ids_list, answer_token_ids, use_tqdm: bool = True) -> np.ndarray:
    """Return raw next-token logits (N x 4) for the answer letters at the end of each prompt."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    answer_token_ids = list(answer_token_ids)
    params = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=len(answer_token_ids),
        allowed_token_ids=answer_token_ids,
    )
    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=list(ids)) for ids in prompt_ids_list],
        params,
        use_tqdm=use_tqdm,
    )
    logits = np.empty((len(outputs), len(answer_token_ids)), dtype=np.float64)
    for row, (ids, output) in enumerate(zip(prompt_ids_list, outputs)):
        if len(output.prompt_token_ids) != len(ids):
            raise RuntimeError("vLLM output order/prompt mismatch")
        step = output.outputs[0].logprobs[0]
        if set(step) != set(answer_token_ids):
            raise RuntimeError(f"Expected logits for exactly {answer_token_ids}, got {sorted(step)}")
        logits[row] = [step[token].logprob for token in answer_token_ids]
    if not np.isfinite(logits).all():
        raise RuntimeError("Non-finite answer logits")
    return logits


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)
