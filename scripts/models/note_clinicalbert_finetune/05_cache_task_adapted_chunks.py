"""Cache chunk embeddings from the Stage 1 task-adapted ClinicalBERT encoder.

This is the boundary between ClinicalBERT task adaptation and later attention
experiments. It does not train attention or classifiers and does not store note
text in the output parquet.
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cache chunk CLS embeddings from task-adapted ClinicalBERT",
    )
    parser.add_argument(
        "--task", choices=["multiclass", "multilabel"], default="multilabel",
    )
    parser.add_argument("--encoder-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--notes-filename", type=str, default="notes_cleaned.csv")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--max-notes-per-encounter", type=int, default=16)
    parser.add_argument("--max-chunks-per-note", type=int, default=16)
    parser.add_argument("--chunk-batch-size", type=int, default=16)
    parser.add_argument("--write-batch-size", type=int, default=1000)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--fold-manifest", type=str, default="")
    parser.add_argument("--outer-fold", type=int, default=-1)
    parser.add_argument("--inner-fold", type=int, default=0)
    parser.add_argument(
        "--all-encounters",
        action="store_true",
        help="Include encounters without a defined Y1 label. Default: Stage 1 labeled cohort only.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def encoder_autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def chunk_text(text: str, tokenizer, max_length: int, overlap: int):
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    stride = max_length - overlap
    chunks = []
    for start in range(0, len(token_ids), stride):
        chunk_ids = token_ids[start : start + max_length]
        chunks.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
        if start + max_length >= len(token_ids):
            break
    return chunks


def load_notes(project_root: Path, args):
    notes_path = project_root / "data" / "processed" / "clean" / args.notes_filename
    columns = ["PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_TYPE2", "NOTE_FULL_TEXT_CLEAN"]
    notes = pd.read_csv(notes_path, usecols=columns).reset_index(names="note_source_row")
    notes = notes.dropna(subset=["NOTE_FULL_TEXT_CLEAN"]).copy()
    notes["NOTE_FULL_TEXT_CLEAN"] = notes["NOTE_FULL_TEXT_CLEAN"].astype(str)
    notes = notes[notes["NOTE_FULL_TEXT_CLEAN"].str.strip().ne("")].copy()
    notes["PATID"] = notes["PATID"].astype(str)
    notes["PATENCCSNID"] = notes["PATENCCSNID"].astype(str)

    if not args.all_encounters:
        ground_truth_dir = project_root / "data" / "processed" / "ground truth"
        if args.task == "multiclass":
            labels = pd.read_parquet(
                ground_truth_dir / "ground_truth_labels.parquet",
                columns=["CSN", "multiclass_label"],
            )
            if labels["multiclass_label"].isna().any():
                raise ValueError("Flat ground truth contains missing multiclass labels")
            labeled_csns = set(labels["CSN"].astype(str))
        else:
            labels = pd.read_csv(
                ground_truth_dir / "HEAL_ground_truth.csv",
                usecols=["CSN", "GT1_Text_Opioid_Related"],
            )
            labeled_csns = set(
                labels.loc[
                    labels["GT1_Text_Opioid_Related"].isin(["Yes", "No"]), "CSN"
                ].astype(str)
            )
        notes = notes[notes["PATENCCSNID"].isin(labeled_csns)].copy()

    if args.outer_fold >= 0:
        default_manifest = (
            project_root / "data" / "processed" / "feature" / "note_embedding"
            / "clinicalbert_task_adapted_multilabel" / "outer_cv" / "fold_manifest.csv"
        )
        manifest_path = (
            Path(args.fold_manifest).expanduser().resolve()
            if args.fold_manifest else default_manifest
        )
        manifest = pd.read_csv(
            manifest_path,
            dtype={"PATID": str, "PATENCCSNID": str},
        )
        inner_column = f"inner_fold_outer_{args.outer_fold}"
        required = {"PATID", "PATENCCSNID", "outer_fold", inner_column}
        missing = required.difference(manifest.columns)
        if missing:
            raise ValueError(f"Fold manifest is missing columns: {sorted(missing)}")
        assignments = manifest[["PATID", "PATENCCSNID", "outer_fold", inner_column]].copy()
        assignments["split"] = "train"
        assignments.loc[
            assignments["outer_fold"] == args.outer_fold, "split"
        ] = "heldout"
        assignments.loc[
            (assignments["outer_fold"] != args.outer_fold)
            & (assignments[inner_column] == args.inner_fold),
            "split",
        ] = "inner_validation"
        notes = notes.merge(
            assignments[["PATID", "PATENCCSNID", "split"]],
            on=["PATID", "PATENCCSNID"],
            how="inner",
            validate="many_to_one",
        )
        if notes["PATENCCSNID"].nunique() != len(manifest):
            raise ValueError("Fold manifest and usable-note encounters do not match exactly")
        notes["outer_fold"] = args.outer_fold
    else:
        notes["split"] = "development"
        notes["outer_fold"] = -1

    notes = notes.sort_values("note_source_row", kind="stable")
    notes["note_index"] = notes.groupby(
        ["PATID", "PATENCCSNID"], sort=False,
    ).cumcount()
    if args.max_notes_per_encounter > 0:
        notes = notes[notes["note_index"] < args.max_notes_per_encounter].copy()
    return notes.reset_index(drop=True)


def main():
    args = parse_args()
    if args.overlap < 0 or args.overlap >= args.max_length:
        raise ValueError("overlap must satisfy 0 <= overlap < max_length")
    if args.chunk_batch_size < 1 or args.write_batch_size < 1:
        raise ValueError("batch sizes must be positive")

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent.parent
    if args.fold_manifest and args.outer_fold < 0:
        raise ValueError("--fold-manifest requires --outer-fold")
    if args.outer_fold >= 5:
        raise ValueError("--outer-fold must be in [0, 5)")
    finetune_family = (
        "clinicalbert_finetune_multiclass"
        if args.task == "multiclass" else "clinicalbert_finetune_multilabel"
    )
    task_family = (
        "clinicalbert_task_adapted_multiclass"
        if args.task == "multiclass" else "clinicalbert_task_adapted_multilabel"
    )
    default_encoder_dir = (
        project_root / "data" / "processed" / "feature" / "note_embedding"
        / finetune_family / "mean_mean" / "task_adapted_encoder"
    )
    default_output_dir = (
        project_root / "data" / "processed" / "feature" / "note_embedding"
        / task_family / "development_global" / "chunk"
    )
    if args.outer_fold >= 0:
        outer_root = (
            project_root / "data" / "processed" / "feature" / "note_embedding"
            / task_family / "outer_cv" / f"fold_{args.outer_fold}"
        )
        default_encoder_dir = outer_root / "stage1" / "task_adapted_encoder"
        default_output_dir = outer_root / "chunk"
    encoder_dir = Path(args.encoder_dir).expanduser().resolve() if args.encoder_dir else default_encoder_dir
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else default_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "clinical_notes_chunk_embeddings.parquet"
    metadata_file = output_dir / "cache_metadata.json"
    if output_file.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_file}")
    if not encoder_dir.exists():
        raise FileNotFoundError(
            f"Standalone encoder not found: {encoder_dir}. Run Stage 1 with the updated script first."
        )

    notes = load_notes(project_root, args)
    tokenizer = AutoTokenizer.from_pretrained(str(encoder_dir), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(encoder_dir), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    embedding_dim = int(encoder.config.hidden_size)
    schema = pa.schema([
        ("PATID", pa.string()),
        ("PATENCCSNID", pa.string()),
        ("NOTE_ENC_DATE", pa.string()),
        ("NOTE_TYPE2", pa.string()),
        ("note_source_row", pa.int64()),
        ("note_index", pa.int32()),
        ("chunk_index", pa.int32()),
        ("num_chunks_total", pa.int32()),
        ("num_chunks_used", pa.int32()),
        ("outer_fold", pa.int8()),
        ("split", pa.string()),
        ("chunk_features", pa.list_(pa.float32(), embedding_dim)),
    ])

    temporary_file = output_file.with_suffix(".tmp.parquet")
    temporary_file.unlink(missing_ok=True)
    writer = pq.ParquetWriter(temporary_file, schema=schema, compression="zstd")
    records = []
    chunks_written = 0

    def flush_records():
        nonlocal records
        if records:
            writer.write_table(pa.Table.from_pylist(records, schema=schema))
            records = []

    try:
        for row in tqdm(notes.itertuples(index=False), total=len(notes), desc="Cache task-adapted chunks"):
            all_chunks = chunk_text(
                str(row.NOTE_FULL_TEXT_CLEAN), tokenizer, args.max_length, args.overlap,
            )
            chunks = all_chunks
            if args.max_chunks_per_note > 0:
                chunks = chunks[: args.max_chunks_per_note]
            if not chunks:
                continue

            note_embeddings = []
            for start in range(0, len(chunks), args.chunk_batch_size):
                batch = chunks[start : start + args.chunk_batch_size]
                inputs = tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=args.max_length,
                )
                inputs.pop("token_type_ids", None)
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with torch.no_grad(), encoder_autocast(device, args.precision):
                    output = encoder(**inputs).last_hidden_state[:, 0, :]
                note_embeddings.extend(output.float().cpu().numpy())

            for chunk_index, embedding in enumerate(note_embeddings):
                records.append({
                    "PATID": str(row.PATID),
                    "PATENCCSNID": str(row.PATENCCSNID),
                    "NOTE_ENC_DATE": "" if pd.isna(row.NOTE_ENC_DATE) else str(row.NOTE_ENC_DATE),
                    "NOTE_TYPE2": "" if pd.isna(row.NOTE_TYPE2) else str(row.NOTE_TYPE2),
                    "note_source_row": int(row.note_source_row),
                    "note_index": int(row.note_index),
                    "chunk_index": int(chunk_index),
                    "num_chunks_total": int(len(all_chunks)),
                    "num_chunks_used": int(len(chunks)),
                    "outer_fold": int(row.outer_fold),
                    "split": str(row.split),
                    "chunk_features": embedding.tolist(),
                })
                chunks_written += 1
                if len(records) >= args.write_batch_size:
                    flush_records()
        flush_records()
    except Exception:
        writer.close()
        temporary_file.unlink(missing_ok=True)
        raise
    else:
        writer.close()
        temporary_file.replace(output_file)

    metadata = {
        "purpose": f"external chunk cache from Stage 1 {args.task} task adaptation",
        "task": args.task,
        "evaluation_scope": "outer_cv" if args.outer_fold >= 0 else "development_global",
        "outer_fold": args.outer_fold if args.outer_fold >= 0 else None,
        "inner_fold": args.inner_fold if args.outer_fold >= 0 else None,
        "encoder_dir": str(encoder_dir),
        "notes_filename": args.notes_filename,
        "output_file": str(output_file),
        "n_encounters": int(notes["PATENCCSNID"].nunique()),
        "n_notes": int(len(notes)),
        "n_chunks": int(chunks_written),
        "embedding_dim": embedding_dim,
        "encounter_ids_by_split": {
            split: sorted(notes.loc[notes["split"] == split, "PATENCCSNID"].unique().tolist())
            for split in sorted(notes["split"].unique())
        },
        "args": vars(args),
    }
    metadata_file.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()