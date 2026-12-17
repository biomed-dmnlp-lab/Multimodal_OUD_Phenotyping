"""Step 1: freeze the ClinicalBERT-matched clinical-note input for zero-shot LLMs.

Reproduces exactly what the canonical ClinicalBERT pipeline
(`note_clinicalbert_finetune/01_finetune_mean_mean.py`, run with
--max-notes-per-encounter 16 --max-chunks-per-note 16 --max-length 512 --overlap 50)
can see per encounter:
    - grouped notes (date x note type) in notes_cleaned.csv row order (chronological),
    - the first 16 notes,
    - per note, the raw text spanned by the first 15*462+512 = 7442 ClinicalBERT tokens.

Writes one 721-row parquet that both Mistral and GPT-OSS read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from oud_utils import MULTICLASS_ORDER, load_multiclass_cohort  # noqa: E402


MAX_NOTES = 16
MAX_CHUNKS = 16
CHUNK_LENGTH = 512
CHUNK_OVERLAP = 50
MAX_BERT_TOKENS = (MAX_CHUNKS - 1) * (CHUNK_LENGTH - CHUNK_OVERLAP) + CHUNK_LENGTH  # 7442
NOTE_HEADER = "[Note {index}]"
NOTE_SEPARATOR = "\n\n"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir", type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "llm_zero_shot"),
    )
    return parser.parse_args()


def truncate_to_bert_window(text: str, tokenizer) -> tuple[str, int, int]:
    """Return (visible_text, visible_bert_tokens, total_bert_tokens)."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if ids != tokenizer.encode(text, add_special_tokens=False):
        raise RuntimeError("Offset tokenization disagrees with ClinicalBERT encode()")
    if len(ids) <= MAX_BERT_TOKENS:
        return text, len(ids), len(ids)
    end_char = encoded["offset_mapping"][MAX_BERT_TOKENS - 1][1]
    return text[:end_char], MAX_BERT_TOKENS, len(ids)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(PROJECT_ROOT / "models" / "ClinicalBERT"), local_files_only=True,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("Need a fast ClinicalBERT tokenizer for offset mapping")

    cohort, _ = load_multiclass_cohort(
        PROJECT_ROOT / "data" / "processed" / "feature" / "structured",
        PROJECT_ROOT / "data" / "processed" / "ground truth" / "ground_truth_labels.parquet",
    )
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    cohort["PATID"] = cohort["PATID"].astype(str)

    # Same filtering and ordering as build_data() in 01_finetune_mean_mean.py.
    notes = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "clean" / "notes_cleaned.csv")
    notes = notes[["PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_TYPE2", "NOTE_FULL_TEXT_CLEAN"]]
    notes = notes.dropna(subset=["NOTE_FULL_TEXT_CLEAN"]).copy()
    notes["NOTE_FULL_TEXT_CLEAN"] = notes["NOTE_FULL_TEXT_CLEAN"].astype(str)
    notes = notes[notes["NOTE_FULL_TEXT_CLEAN"].str.strip() != ""]
    notes["PATENCCSNID"] = notes["PATENCCSNID"].astype(str)
    notes["PATID"] = notes["PATID"].astype(str)
    notes_by_encounter = {key: frame for key, frame in notes.groupby("PATENCCSNID", sort=False)}

    rows = []
    for record in cohort.itertuples(index=False):
        frame = notes_by_encounter.get(record.PATENCCSNID)
        if frame is None or frame.empty:
            raise ValueError(f"Analysis encounter {record.PATENCCSNID} has no notes")
        if set(frame["PATID"]) != {record.PATID}:
            raise ValueError(f"PATID mismatch for encounter {record.PATENCCSNID}")
        selected = frame.iloc[:MAX_NOTES]

        note_texts, note_blocks, visible_tokens, total_tokens = [], [], [], []
        for index, raw in enumerate(selected["NOTE_FULL_TEXT_CLEAN"], start=1):
            visible, n_visible, n_total = truncate_to_bert_window(raw.strip(), tokenizer)
            note_texts.append(visible)
            note_blocks.append(NOTE_HEADER.format(index=index) + "\n" + visible)
            visible_tokens.append(n_visible)
            total_tokens.append(n_total)

        rows.append({
            "PATENCCSNID": record.PATENCCSNID,
            "PATID": record.PATID,
            "true_class": record.multiclass_label,
            "true_class_id": int(record.class_id),
            "n_available_notes": int(len(frame)),
            "selected_note_count": int(len(selected)),
            "n_notes_bert_truncated": int(sum(v < t for v, t in zip(visible_tokens, total_tokens))),
            "note_dates": selected["NOTE_ENC_DATE"].astype(str).tolist(),
            "note_types": selected["NOTE_TYPE2"].astype(str).tolist(),
            "note_bert_tokens_visible": visible_tokens,
            "note_bert_tokens_total": total_tokens,
            "note_texts": note_texts,
            "note_blocks": note_blocks,
            "encounter_text": NOTE_SEPARATOR.join(note_blocks),
        })

    frame = pd.DataFrame(rows).sort_values("PATENCCSNID", kind="stable").reset_index(drop=True)
    if frame["PATENCCSNID"].duplicated().any():
        raise ValueError("Duplicate encounters in frozen input")

    output_path = output_dir / "llm_encounter_inputs.parquet"
    frame.to_parquet(output_path, index=False)

    content_hash = hashlib.sha256()
    for record in frame.itertuples(index=False):
        content_hash.update(f"{record.PATENCCSNID}\t{record.true_class}\t".encode())
        content_hash.update(record.encounter_text.encode())
        content_hash.update(b"\x00")

    class_counts = frame["true_class"].value_counts().reindex(MULTICLASS_ORDER).fillna(0).astype(int)
    manifest = {
        "file": str(output_path.relative_to(PROJECT_ROOT)),
        "file_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "content_sha256": content_hash.hexdigest(),
        "n_encounters": int(len(frame)),
        "n_patients": int(frame["PATID"].nunique()),
        "class_counts": class_counts.to_dict(),
        "selection": {
            "notes_file": "data/processed/clean/notes_cleaned.csv",
            "note_order": "file row order (chronological grouped notes)",
            "max_notes_per_encounter": MAX_NOTES,
            "max_chunks_per_note": MAX_CHUNKS,
            "chunk_length": CHUNK_LENGTH,
            "chunk_overlap": CHUNK_OVERLAP,
            "max_bert_tokens_per_note": MAX_BERT_TOKENS,
            "note_header": NOTE_HEADER,
            "note_separator": NOTE_SEPARATOR,
        },
        "n_encounters_over_16_notes": int((frame["n_available_notes"] > MAX_NOTES).sum()),
        "n_selected_notes": int(frame["selected_note_count"].sum()),
        "n_notes_bert_truncated": int(frame["n_notes_bert_truncated"].sum()),
        "encounter_text_chars": {
            "median": float(frame["encounter_text"].str.len().median()),
            "max": int(frame["encounter_text"].str.len().max()),
        },
    }
    (output_dir / "llm_encounter_inputs_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
