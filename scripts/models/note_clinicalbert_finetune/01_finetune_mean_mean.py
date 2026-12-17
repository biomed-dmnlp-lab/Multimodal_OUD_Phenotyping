# ============================================================================
# End-to-End Fine-Tuning (Mean->Mean, FLAT FOUR-CLASS)
# encounter -> notes -> chunks -> ClinicalBERT -> mean chunk -> mean note -> classifier
#
# Run examples (no tuning):
# python scripts/models/note_clinicalbert_finetune/01_finetune_mean_mean.py --epochs 3 --chunk-batch-size 2 --max-notes-per-encounter 4 --max-chunks-per-note 4 --max-length 512 --lr 1e-5
#
# Run examples (with Optuna tuning + final train):
# python scripts/models/note_clinicalbert_finetune/01_finetune_mean_mean.py --use-optuna --optuna-trials 20 --tune-epochs 1 --epochs 3 --chunk-batch-size 4 --max-notes-per-encounter 4 --max-chunks-per-note 4 --max-length 512 --lr 1e-5
#
# Run examples (with Optuna tuning only):
# python scripts/models/note_clinicalbert_finetune/01_finetune_mean_mean.py --use-optuna --optuna-only --optuna-trials 20 --tune-epochs 1 --chunk-batch-size 4 --max-notes-per-encounter 4 --max-chunks-per-note 4 --max-length 512 --lr 1e-5
# ============================================================================

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


CLASS_ORDER = (
    "non_related",
    "related_no_overdose",
    "overdose_unintentional",
    "overdose_intentional",
)
CLASS_TO_ID = {label: index for index, label in enumerate(CLASS_ORDER)}


def encoder_autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end ClinicalBERT fine-tuning for flat four-class classification",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--chunk-batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-encounters", type=int, default=0)
    parser.add_argument("--max-notes-per-encounter", type=int, default=0)
    parser.add_argument("--max-chunks-per-note", type=int, default=0)
    parser.add_argument("--use-optuna", action="store_true")
    parser.add_argument("--optuna-trials", type=int, default=20)
    parser.add_argument("--optuna-timeout", type=int, default=0)
    parser.add_argument(
        "--optuna-study-name", type=str,
        default="clinicalbert_finetune_mean_mean_multiclass",
    )
    parser.add_argument("--optuna-storage", type=str, default="")
    parser.add_argument("--tune-epochs", type=int, default=1)
    parser.add_argument("--optuna-only", action="store_true")
    parser.add_argument("--notes-filename", type=str, default="notes_cleaned.csv",
                        help="File under data/processed/clean/ to read")
    parser.add_argument("--output-suffix", type=str, default="_multiclass",
                        help="Suffix appended to clinicalbert_finetune output dir name")
    parser.add_argument("--outer-fold", type=int, default=-1,
                        help="Outer fold index for leakage-free encoder adaptation (default: -1 = development mode)")
    parser.add_argument("--inner-fold", type=int, default=0,
                        help="Inner validation fold index within the outer training set")
    parser.add_argument("--fold-manifest", type=str, default="",
                        help="Path to the outer-CV fold manifest CSV (defaults to the canonical partition-B manifest)")
    parser.add_argument("--output-dir", type=str, default="",
                        help="Explicit output directory; overrides the routing based on --outer-fold")
    parser.add_argument("--skip-embedding-export", action="store_true",
                        help="Skip encounter embedding export (chunk cache script produces embeddings in outer mode)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader worker processes (0 keeps prior behavior). "
                             "Values >0 enable pin_memory + persistent_workers + prefetch.")
    return parser.parse_args()


class EncounterDataset(Dataset):
    def __init__(self, df_encounters: pd.DataFrame):
        self.df = df_encounters.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            "PATID": row["PATID"],
            "PATENCCSNID": row["PATENCCSNID"],
            "note_texts": row["note_texts"],
            "label": int(row["label"]),
        }


def collate_fn(batch):
    return batch


def _loader_kwargs(num_workers: int) -> dict:
    # Attach pin_memory + persistent workers only when async workers are requested;
    # keeps default behavior unchanged when --num-workers is omitted.
    if num_workers <= 0:
        return {}
    return {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 2,
    }


def chunk_text(text: str, tokenizer, max_length: int = 512, overlap: int = 50):
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) == 0:
        return []

    stride = max_length - overlap
    chunks = []
    for i in range(0, len(token_ids), stride):
        chunk_ids = token_ids[i : i + max_length]
        chunks.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
        if i + max_length >= len(token_ids):
            break
    return chunks


class HierarchicalMeanClassifier(nn.Module):
    def __init__(
        self,
        model_path: Path,
        dropout: float = 0.2,
        precision: str = "fp32",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        self.precision = precision
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        hidden = int(self.encoder.config.hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(CLASS_ORDER)),
        )

    def encode_chunks(self, tokenizer, chunk_texts, device, max_length: int, chunk_batch_size: int):
        all_cls = []
        for i in range(0, len(chunk_texts), chunk_batch_size):
            batch_texts = chunk_texts[i : i + chunk_batch_size]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=max_length,
            )
            # DistilBERT-based checkpoints do not accept token_type_ids.
            inputs.pop("token_type_ids", None)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with encoder_autocast(device, self.precision):
                outputs = self.encoder(**inputs)
                cls = outputs.last_hidden_state[:, 0, :]
            cls = cls.float()
            all_cls.append(cls)
        return torch.cat(all_cls, dim=0)

    def encode_single_encounter(
        self,
        tokenizer,
        note_texts,
        device,
        max_length: int,
        overlap: int,
        chunk_batch_size: int,
        max_notes_per_encounter: int,
        max_chunks_per_note: int,
    ):
        note_embeddings = []

        use_notes = note_texts
        if max_notes_per_encounter > 0:
            use_notes = use_notes[:max_notes_per_encounter]

        for note_text in use_notes:
            note_text = str(note_text).strip()
            if not note_text:
                continue

            chunks = chunk_text(note_text, tokenizer, max_length=max_length, overlap=overlap)
            if len(chunks) == 0:
                continue

            if max_chunks_per_note > 0:
                chunks = chunks[:max_chunks_per_note]

            chunk_embeddings = self.encode_chunks(tokenizer, chunks, device, max_length, chunk_batch_size)
            note_emb = chunk_embeddings.mean(dim=0)
            note_embeddings.append(note_emb)

        if len(note_embeddings) == 0:
            hidden = int(self.encoder.config.hidden_size)
            encounter_emb = torch.zeros(hidden, dtype=torch.float32, device=device)
        else:
            encounter_emb = torch.stack(note_embeddings, dim=0).mean(dim=0)

        logits = self.classifier(encounter_emb)
        return logits, encounter_emb


@torch.no_grad()
def evaluate(model, tokenizer, loader, criterion, device, args):
    model.eval()
    losses = []
    y_true = []
    y_prob = []

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        logits = []
        labels = []

        for sample in batch:
            sample_logits, _ = model.encode_single_encounter(
                tokenizer=tokenizer,
                note_texts=sample["note_texts"],
                device=device,
                max_length=args.max_length,
                overlap=args.overlap,
                chunk_batch_size=args.chunk_batch_size,
                max_notes_per_encounter=args.max_notes_per_encounter,
                max_chunks_per_note=args.max_chunks_per_note,
            )
            logits.append(sample_logits)
            labels.append(int(sample["label"]))

        logits_t = torch.stack(logits)
        labels_t = torch.tensor(labels, dtype=torch.long, device=device)
        loss = criterion(logits_t, labels_t)
        losses.append(loss.item())

        probs = torch.softmax(logits_t, dim=1).detach().cpu().numpy()
        y_prob.extend(probs.tolist())
        y_true.extend([int(x) for x in labels])

    y_prob_array = np.asarray(y_prob)
    y_pred = y_prob_array.argmax(axis=1)
    metrics = {
        "loss": float(np.mean(losses)) if losses else np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else np.nan,
        "precision_macro": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0,
        )) if y_true else np.nan,
        "recall_macro": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0,
        )) if y_true else np.nan,
        "f1_macro": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0,
        )) if y_true else np.nan,
        "roc_auc_macro_ovr": float(roc_auc_score(
            y_true, y_prob_array, multi_class="ovr", average="macro",
            labels=np.arange(len(CLASS_ORDER)),
        )) if set(y_true) == set(range(len(CLASS_ORDER))) else np.nan,
    }
    return metrics


def build_data(project_root: Path, args):
    notes_path = project_root / "data" / "processed" / "clean" / args.notes_filename
    labels_path = project_root / "data" / "processed" / "ground truth" / "ground_truth_labels.parquet"

    df_notes = pd.read_csv(str(notes_path))
    df_notes = df_notes[["PATID", "PATENCCSNID", "NOTE_FULL_TEXT_CLEAN"]].copy()
    df_notes = df_notes.dropna(subset=["NOTE_FULL_TEXT_CLEAN"])
    df_notes["NOTE_FULL_TEXT_CLEAN"] = df_notes["NOTE_FULL_TEXT_CLEAN"].astype(str)
    df_notes = df_notes[df_notes["NOTE_FULL_TEXT_CLEAN"].str.strip() != ""]

    df_labels = pd.read_parquet(str(labels_path))
    required = {"CSN", "multiclass_label"}
    missing = required.difference(df_labels.columns)
    if missing:
        raise ValueError(f"Ground truth is missing columns: {sorted(missing)}")
    unknown = set(df_labels["multiclass_label"]).difference(CLASS_ORDER)
    if unknown:
        raise ValueError(f"Unknown multiclass labels: {sorted(unknown)}")
    df_labels["label"] = df_labels["multiclass_label"].map(CLASS_TO_ID).astype(int)

    df_notes["PATENCCSNID"] = df_notes["PATENCCSNID"].astype(str)
    df_labels["CSN"] = df_labels["CSN"].astype(str)

    df_notes_labeled = df_notes.merge(
        df_labels[["CSN", "label"]], left_on="PATENCCSNID", right_on="CSN", how="inner"
    )

    df_encounters = (
        df_notes_labeled.groupby(["PATID", "PATENCCSNID", "label"], as_index=False)["NOTE_FULL_TEXT_CLEAN"]
        .apply(list)
        .rename(columns={"NOTE_FULL_TEXT_CLEAN": "note_texts"})
    )

    if args.max_encounters > 0:
        per_class = max(1, args.max_encounters // len(CLASS_ORDER))
        sampled = [
            frame.sample(min(len(frame), per_class), random_state=args.random_state)
            for _, frame in df_encounters.groupby("label", sort=True)
        ]
        df_encounters = pd.concat(sampled).sample(
            frac=1.0, random_state=args.random_state,
        ).reset_index(drop=True)

    return df_encounters


@torch.no_grad()
def export_encounter_embeddings(model, tokenizer, df_encounters, device, args, output_file: Path):
    model.eval()
    rows = []

    for _, row in tqdm(df_encounters.iterrows(), total=len(df_encounters), desc="Export embeddings"):
        _, encounter_emb = model.encode_single_encounter(
            tokenizer=tokenizer,
            note_texts=row["note_texts"],
            device=device,
            max_length=args.max_length,
            overlap=args.overlap,
            chunk_batch_size=args.chunk_batch_size,
            max_notes_per_encounter=args.max_notes_per_encounter,
            max_chunks_per_note=args.max_chunks_per_note,
        )
        rows.append(
            {
                "PATID": row["PATID"],
                "PATENCCSNID": row["PATENCCSNID"],
                "num_notes": int(len(row["note_texts"])),
                "encounter_embedding": encounter_emb.detach().cpu().numpy().tolist(),
            }
        )

    pd.DataFrame(rows).to_parquet(str(output_file), index=False, engine="pyarrow")


def train_one_setting(train_df, test_df, model_path: Path, device, run_args, trial=None):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = HierarchicalMeanClassifier(
        model_path=model_path,
        dropout=run_args.dropout,
        precision=run_args.precision,
        gradient_checkpointing=run_args.gradient_checkpointing,
    ).to(device)

    train_loader = DataLoader(
        EncounterDataset(train_df),
        batch_size=run_args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        **_loader_kwargs(getattr(run_args, "num_workers", 0)),
    )
    test_loader = DataLoader(
        EncounterDataset(test_df),
        batch_size=run_args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        **_loader_kwargs(getattr(run_args, "num_workers", 0)),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=run_args.lr, weight_decay=run_args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    history = []
    best_auc = -1.0
    best_state_dict = None

    for epoch in range(1, run_args.epochs + 1):
        model.train()
        train_losses = []
        train_y = []
        train_prob = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{run_args.epochs}"):
            logits = []
            labels = []

            for sample in batch:
                sample_logits, _ = model.encode_single_encounter(
                    tokenizer=tokenizer,
                    note_texts=sample["note_texts"],
                    device=device,
                    max_length=run_args.max_length,
                    overlap=run_args.overlap,
                    chunk_batch_size=run_args.chunk_batch_size,
                    max_notes_per_encounter=run_args.max_notes_per_encounter,
                    max_chunks_per_note=run_args.max_chunks_per_note,
                )
                logits.append(sample_logits)
                labels.append(int(sample["label"]))

            logits_t = torch.stack(logits)
            labels_t = torch.tensor(labels, dtype=torch.long, device=device)
            loss = criterion(logits_t, labels_t)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            probs = torch.softmax(logits_t, dim=1).detach().cpu().numpy()
            train_prob.extend(probs.tolist())
            train_y.extend([int(x) for x in labels])

        train_auc = (
            roc_auc_score(
                train_y, np.asarray(train_prob), multi_class="ovr", average="macro",
                labels=np.arange(len(CLASS_ORDER)),
            )
            if set(train_y) == set(range(len(CLASS_ORDER))) else np.nan
        )
        train_metrics = {
            "loss": float(np.mean(train_losses)),
            "roc_auc": float(train_auc),
        }

        test_metrics = evaluate(model, tokenizer, test_loader, criterion, device, run_args)

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_roc_auc": train_metrics["roc_auc"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_precision_macro": test_metrics["precision_macro"],
            "test_recall_macro": test_metrics["recall_macro"],
            "test_f1_macro": test_metrics["f1_macro"],
            "test_roc_auc_macro_ovr": test_metrics["roc_auc_macro_ovr"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={row['train_loss']:.4f} train_auc={row['train_roc_auc']:.4f} | "
            f"test_loss={row['test_loss']:.4f} "
            f"test_macro_auc={row['test_roc_auc_macro_ovr']:.4f}"
        )

        test_auc = row["test_roc_auc_macro_ovr"]
        if not np.isnan(test_auc) and test_auc > best_auc:
            best_auc = test_auc
            best_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        if trial is not None:
            trial_value = float(test_auc) if not np.isnan(test_auc) else 0.0
            trial.report(trial_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned("Pruned by Optuna based on macro OVR ROC-AUC.")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "history": history,
        "best_auc": float(best_auc),
    }


def split_from_manifest(df_encounters, manifest_path: Path, outer_fold: int, inner_fold: int):
    manifest = pd.read_csv(
        manifest_path,
        dtype={"PATID": str, "PATENCCSNID": str},
    )
    inner_column = f"inner_fold_outer_{outer_fold}"
    required = {"PATID", "PATENCCSNID", "outer_fold", inner_column}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Fold manifest is missing columns: {sorted(missing)}")
    if manifest["PATENCCSNID"].duplicated().any():
        raise ValueError("Fold manifest contains duplicate encounter IDs")
    if outer_fold not in set(manifest["outer_fold"]):
        raise ValueError(f"outer_fold {outer_fold} is not present in the fold manifest")
    available_inner = set(manifest.loc[manifest["outer_fold"] != outer_fold, inner_column])
    if inner_fold not in available_inner:
        raise ValueError(
            f"inner_fold {inner_fold} is not available for outer_fold {outer_fold}: "
            f"{sorted(available_inner)}"
        )

    data = df_encounters.copy()
    data["PATID"] = data["PATID"].astype(str)
    data["PATENCCSNID"] = data["PATENCCSNID"].astype(str)
    assignments = manifest[["PATID", "PATENCCSNID", "outer_fold", inner_column]]
    missing_notes = set(assignments["PATENCCSNID"]).difference(data["PATENCCSNID"])
    if missing_notes:
        raise ValueError(
            f"Manifest encounters have no usable notes: {sorted(missing_notes)[:5]}"
        )
    extra_encounters = set(data["PATENCCSNID"]).difference(assignments["PATENCCSNID"])
    if extra_encounters:
        print(
            f"Restricting Stage 1 to the analysis manifest; "
            f"dropping {len(extra_encounters)} labeled encounters outside it."
        )
        data = data[data["PATENCCSNID"].isin(assignments["PATENCCSNID"])].copy()
    data = data.merge(
        assignments,
        on=["PATID", "PATENCCSNID"],
        how="left",
        validate="one_to_one",
    )
    if data["outer_fold"].isna().any():
        missing_ids = data.loc[data["outer_fold"].isna(), "PATENCCSNID"].tolist()
        raise ValueError(f"Encounters are missing from the fold manifest: {missing_ids[:5]}")

    heldout_mask = data["outer_fold"] == outer_fold
    validation_mask = ~heldout_mask & (data[inner_column] == inner_fold)
    train_mask = ~heldout_mask & ~validation_mask
    data["split"] = np.select(
        [heldout_mask, validation_mask],
        ["heldout", "inner_validation"],
        default="train",
    )

    patient_sets = {
        split: set(data.loc[data["split"] == split, "PATID"])
        for split in ("train", "inner_validation", "heldout")
    }
    if patient_sets["train"] & patient_sets["inner_validation"]:
        raise ValueError("Patient overlap between train and inner_validation")
    if patient_sets["train"] & patient_sets["heldout"]:
        raise ValueError("Patient overlap between train and heldout")
    if patient_sets["inner_validation"] & patient_sets["heldout"]:
        raise ValueError("Patient overlap between inner_validation and heldout")

    train_df = data[data["split"] == "train"].reset_index(drop=True)
    validation_df = data[data["split"] == "inner_validation"].reset_index(drop=True)
    heldout_df = data[data["split"] == "heldout"].reset_index(drop=True)
    split_manifest = data[["PATID", "PATENCCSNID", "outer_fold", inner_column, "split"]].copy()
    return train_df, validation_df, heldout_df, split_manifest


def main():
    args = parse_args()
    set_seed(args.random_state)
    # Enables autotuner for repeated same-shape convs; safe here (variable-length inputs are chunked at fixed max_length).
    torch.backends.cudnn.benchmark = True

    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent.parent

    model_path = project_root / "models" / "ClinicalBERT"
    outer_mode = args.outer_fold >= 0
    if args.fold_manifest and not outer_mode:
        raise ValueError("--fold-manifest requires --outer-fold")
    if outer_mode and args.outer_fold >= 5:
        raise ValueError("--outer-fold must be in [0, 5)")

    default_manifest = (
        project_root / "data" / "processed" / "feature" / "note_embedding"
        / "clinicalbert_task_adapted_multilabel" / "outer_cv" / "fold_manifest.csv"
    )

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    elif outer_mode:
        output_dir = (
            project_root / "data" / "processed" / "feature" / "note_embedding"
            / "clinicalbert_task_adapted_multiclass" / "outer_cv"
            / f"fold_{args.outer_fold}" / "stage1"
        )
    else:
        output_dir = (
            project_root
            / "data"
            / "processed"
            / "feature"
            / "note_embedding"
            / f"clinicalbert_finetune{args.output_suffix}"
            / "mean_mean"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("End-to-End Fine-Tuning (Mean->Mean)")
    print("=" * 80)
    print(f"Model path: {model_path}")
    print(f"Notes file : {args.notes_filename}")
    print(f"Output dir: {output_dir}")
    print(f"Precision : {args.precision}")
    print(f"Gradient checkpointing: {args.gradient_checkpointing}")

    df_encounters = build_data(project_root, args)
    y = df_encounters["label"].to_numpy()

    print(f"Total labeled encounters used: {len(df_encounters)}")
    print("Class counts:")
    print(df_encounters["label"].value_counts().sort_index().to_string())

    manifest_path = None
    heldout_df = None
    if outer_mode:
        manifest_path = (
            Path(args.fold_manifest).expanduser().resolve()
            if args.fold_manifest else default_manifest
        )
        train_df, test_df, heldout_df, split_manifest = split_from_manifest(
            df_encounters, manifest_path, args.outer_fold, args.inner_fold,
        )
        split_manifest.to_csv(output_dir / "split_manifest.csv", index=False)
        # test_df here is the inner-validation set used for encoder model selection.
    else:
        train_df, test_df = train_test_split(
            df_encounters,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=y,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

    print(f"Train encounters: {len(train_df)}")
    print(f"Inner validation / test encounters: {len(test_df)}")
    if heldout_df is not None:
        print(f"Held-out encounters (untouched): {len(heldout_df)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    optuna_info = None
    if args.use_optuna:
        optuna_dir = output_dir / "optuna"
        optuna_dir.mkdir(parents=True, exist_ok=True)

        storage = args.optuna_storage.strip()
        if not storage:
            storage = f"sqlite:///{(optuna_dir / 'study.db').resolve()}"

        print("\n" + "=" * 80)
        print("Starting Optuna tuning")
        print(f"Study: {args.optuna_study_name}")
        print(f"Storage: {storage}")
        print(f"Trials: {args.optuna_trials}, timeout: {args.optuna_timeout}s")
        print("=" * 80)

        tune_base = argparse.Namespace(**vars(args))
        tune_base.epochs = args.tune_epochs

        sampler = optuna.samplers.TPESampler(seed=args.random_state)
        study = optuna.create_study(
            study_name=args.optuna_study_name,
            direction="maximize",
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )

        def objective(trial):
            tune_args = argparse.Namespace(**vars(tune_base))
            tune_args.lr = trial.suggest_float("lr", 5e-6, 5e-5, log=True)
            tune_args.weight_decay = trial.suggest_float("weight_decay", 1e-6, 5e-3, log=True)
            tune_args.dropout = trial.suggest_float("dropout", 0.1, 0.5)
            tune_args.chunk_batch_size = trial.suggest_categorical("chunk_batch_size", [2, 4, 8, 12, 16])

            if args.max_notes_per_encounter <= 0:
                tune_args.max_notes_per_encounter = trial.suggest_categorical(
                    "max_notes_per_encounter", [4, 6, 8, 12]
                )
            if args.max_chunks_per_note <= 0:
                tune_args.max_chunks_per_note = trial.suggest_categorical(
                    "max_chunks_per_note", [4, 6, 8, 12]
                )

            tune_seed = args.random_state + int(trial.number)
            set_seed(tune_seed)
            try:
                run_result = train_one_setting(
                    train_df=train_df,
                    test_df=test_df,
                    model_path=model_path,
                    device=device,
                    run_args=tune_args,
                    trial=trial,
                )
                score = run_result["best_auc"]
                if np.isnan(score) or score < 0:
                    score = 0.0
                return float(score)
            except torch.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise optuna.TrialPruned(f"Pruned due to CUDA OOM: {exc}") from exc
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise optuna.TrialPruned(f"Pruned due to CUDA OOM: {exc}") from exc
                raise

        timeout = args.optuna_timeout if args.optuna_timeout > 0 else None
        study.optimize(objective, n_trials=args.optuna_trials, timeout=timeout, gc_after_trial=True)

        trials_df = study.trials_dataframe()
        trials_file = optuna_dir / "optuna_trials.csv"
        trials_df.to_csv(trials_file, index=False)

        if study.best_trial is not None:
            best_params = study.best_trial.params
            args.lr = float(best_params.get("lr", args.lr))
            args.weight_decay = float(best_params.get("weight_decay", args.weight_decay))
            args.dropout = float(best_params.get("dropout", args.dropout))
            args.chunk_batch_size = int(best_params.get("chunk_batch_size", args.chunk_batch_size))
            if "max_notes_per_encounter" in best_params:
                args.max_notes_per_encounter = int(best_params["max_notes_per_encounter"])
            if "max_chunks_per_note" in best_params:
                args.max_chunks_per_note = int(best_params["max_chunks_per_note"])

            optuna_info = {
                "study_name": args.optuna_study_name,
                "storage": storage,
                "best_value": float(study.best_value),
                "best_trial_number": int(study.best_trial.number),
                "best_params": best_params,
                "trials_file": str(trials_file),
            }
            (optuna_dir / "optuna_best_result.json").write_text(json.dumps(optuna_info, indent=2))

            print("\nOptuna best params selected for final training:")
            print(json.dumps(best_params, indent=2))

        if args.optuna_only:
            print("\nOptuna-only mode: skip final full training.")
            return

    set_seed(args.random_state)
    run_result = train_one_setting(
        train_df=train_df,
        test_df=test_df,
        model_path=model_path,
        device=device,
        run_args=args,
    )

    model = run_result["model"]
    tokenizer = run_result["tokenizer"]
    history = run_result["history"]
    best_auc = run_result["best_auc"]

    history_df = pd.DataFrame(history)
    history_file = output_dir / "training_history.csv"
    history_df.to_csv(history_file, index=False)

    model_file = output_dir / "finetuned_model_mean_mean.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "best_test_macro_ovr_auc": float(best_auc),
            "class_order": list(CLASS_ORDER),
            "args": vars(args),
        },
        model_file,
    )

    encoder_dir = output_dir / "task_adapted_encoder"
    model.encoder.save_pretrained(str(encoder_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(encoder_dir))

    emb_train_file = output_dir / "encounter_embeddings_mean_mean_finetuned_train.parquet"
    emb_test_file = output_dir / "encounter_embeddings_mean_mean_finetuned_test.parquet"

    if args.skip_embedding_export or heldout_df is not None:
        emb_train_file = None
        emb_test_file = None
        print("Skipping encounter embedding export (chunk cache script handles fold-specific embeddings).")
    else:
        export_encounter_embeddings(model, tokenizer, train_df, device, args, emb_train_file)
        export_encounter_embeddings(model, tokenizer, test_df, device, args, emb_test_file)

    summary = {
        "setting": "end_to_end_finetune_mean_mean",
        "evaluation_scope": "outer_cv" if heldout_df is not None else "development_global",
        "outer_fold": args.outer_fold if heldout_df is not None else None,
        "inner_fold": args.inner_fold if heldout_df is not None else None,
        "fold_manifest": str(manifest_path) if manifest_path is not None else None,
        "n_encounters_total": int(len(df_encounters)),
        "n_train": int(len(train_df)),
        "n_inner_validation": int(len(test_df)),
        "n_heldout": int(len(heldout_df)) if heldout_df is not None else 0,
        "best_test_macro_ovr_auc": float(best_auc),
        "class_order": list(CLASS_ORDER),
        "optuna": optuna_info,
        "output_files": {
            "history": str(history_file),
            "model": str(model_file),
            "task_adapted_encoder": str(encoder_dir),
            "train_embeddings": str(emb_train_file) if emb_train_file is not None else None,
            "test_embeddings": str(emb_test_file) if emb_test_file is not None else None,
            "split_manifest": (
                str(output_dir / "split_manifest.csv") if heldout_df is not None else None
            ),
        },
        "args": vars(args),
    }

    summary_file = output_dir / "run_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 80)
    print("Fine-tuning complete")
    print(f"Best test macro OVR ROC-AUC: {best_auc:.4f}")
    print(f"History: {history_file}")
    print(f"Model: {model_file}")
    print(f"Task-adapted encoder: {encoder_dir}")
    if emb_train_file is not None:
        print(f"Embeddings(train): {emb_train_file}")
    if emb_test_file is not None:
        print(f"Embeddings(test): {emb_test_file}")
    print(f"Summary: {summary_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
