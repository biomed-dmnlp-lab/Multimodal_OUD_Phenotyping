# ============================================================================
# End-to-End Fine-Tuning (Full Attention, MULTI-LABEL)
#
# Companion to 02_finetune_attention.py: same backbone but the classifier head
# outputs 3 logits (Y1, Y2, Y3) with masked BCE so the encoder retains signal
# relevant to Y2/Y3 as well.
#
# Attention modes (--attention-mode):
#   per_label (default): each label owns its own chunk / note softmax and
#     classifier head, so the pooling can select label-specific evidence.
#     Encounter embedding shape is (num_labels, D); export flattens to
#     (num_labels * D,).
#   shared: a single softmax is shared across all labels (legacy behavior).
#
# Label sources (HEAL_ground_truth.csv):
#   Y1 = GT1_Text_Opioid_Related        (Yes/No -> 1/0; drop 'Unsure')
#   Y2 = GT1_Text_Opioid_Overdose       (Yes/No -> 1/0; masked to Y1==1)
#   Y3 = GT1_Text_Opioid_Intentionality (Intentional/likely intentional -> 1;
#                                        Unintentional/likely unintentional -> 0;
#                                        masked to Y2==1)
#
# Run examples (no tuning, full attention, per-label pooling):
# python scripts/models/note_clinicalbert_finetune/04_finetune_attention_multilabel.py --variant full_attention --epochs 3 --chunk-batch-size 4 --max-notes-per-encounter 4 --max-chunks-per-note 4 --max-length 512 --lr 1e-5
#
# Run examples (legacy shared attention, for ablation):
# python scripts/models/note_clinicalbert_finetune/04_finetune_attention_multilabel.py --variant full_attention --attention-mode shared --epochs 3 --chunk-batch-size 4 --max-notes-per-encounter 4 --max-chunks-per-note 4 --max-length 512 --lr 1e-5
#
# Run examples (with Optuna tuning + final train):
# python scripts/models/note_clinicalbert_finetune/04_finetune_attention_multilabel.py --variant full_attention --use-optuna --optuna-trials 20 --tune-epochs 1 --epochs 3 --chunk-batch-size 4 --max-notes-per-encounter 4 --max-chunks-per-note 4 --max-length 512 --lr 1e-5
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def encoder_autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


LABEL_KEYS = ("y1", "y2", "y3")


class ScalarAttention(nn.Module):
    """Scalar attention scorer.

    With ``num_outputs=1`` returns a (N,) score tensor (legacy behavior).
    With ``num_outputs>1`` returns a (N, num_outputs) tensor so each label
    can own an independent scalar score per input token/chunk/note.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, num_outputs: int = 1):
        super().__init__()
        self.num_outputs = num_outputs
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        if self.num_outputs == 1:
            return y.squeeze(-1)
        return y


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end ClinicalBERT fine-tuning (attention) with multi-label head",
    )
    parser.add_argument(
        "--variant", type=str, choices=["full_attention"],
        default="full_attention",
    )
    parser.add_argument(
        "--attention-mode", type=str, choices=["per_label", "shared"],
        default="per_label",
        help="per_label: each label owns its own softmax + classifier head "
             "(recommended for multi-label). shared: one softmax shared across "
             "labels (legacy).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--hidden-dim", type=int, default=128)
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
        default="clinicalbert_finetune_attention_multilabel",
    )
    parser.add_argument("--optuna-storage", type=str, default="")
    parser.add_argument("--tune-epochs", type=int, default=1)
    parser.add_argument("--optuna-only", action="store_true")

    parser.add_argument(
        "--notes-filename", type=str, default="notes_cleaned.csv",
        help="Filename under data/processed/clean/ used as the notes source.",
    )
    parser.add_argument(
        "--output-suffix", type=str, default="_multilabel",
        help="Suffix appended to the clinicalbert_finetune output directory. "
             "Defaults to '_multilabel' so files do not clash with the single-label "
             "fine-tune outputs.",
    )

    parser.add_argument("--loss-weight-y1", type=float, default=1.0)
    parser.add_argument("--loss-weight-y2", type=float, default=1.0)
    parser.add_argument("--loss-weight-y3", type=float, default=1.0)
    parser.add_argument("--auto-pos-weight", action="store_true",
                        help="Apply BCEWithLogitsLoss pos_weight per head, computed on train set.")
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
            "y1": int(row["y1"]),
            "y2": int(row["y2"]),
            "y3": int(row["y3"]),
            "m1": float(row["m1"]),
            "m2": float(row["m2"]),
            "m3": float(row["m3"]),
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


class HierarchicalAttentionMultiLabelFineTuner(nn.Module):
    def __init__(
        self, model_path: Path, hidden_dim: int = 128, dropout: float = 0.2,
        note_pooling: str = "mean", num_labels: int = 3,
        attention_mode: str = "per_label",
        precision: str = "fp32",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if attention_mode not in ("per_label", "shared"):
            raise ValueError(f"Unknown attention_mode: {attention_mode}")
        self.encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        self.precision = precision
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.embedding_dim = int(self.encoder.config.hidden_size)
        self.note_pooling = note_pooling
        self.num_labels = num_labels
        self.attention_mode = attention_mode

        if attention_mode == "per_label":
            # One scalar score per (chunk, label) so each label softmaxes independently.
            self.chunk_scorer = ScalarAttention(
                self.embedding_dim, hidden_dim, dropout, num_outputs=num_labels,
            )
            if self.note_pooling == "attention":
                self.note_scorers = nn.ModuleList([
                    ScalarAttention(self.embedding_dim, hidden_dim, dropout)
                    for _ in range(num_labels)
                ])
            else:
                self.note_scorers = None
            self.note_scorer = None
            self.classifier = None
            # Independent MLP head per label so the shared attention pool does
            # not get co-opted by whichever label dominates the gradient.
            self.classifiers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.embedding_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_labels)
            ])
        else:
            # Legacy shared-attention behavior (kept for ablation).
            self.chunk_scorer = ScalarAttention(self.embedding_dim, hidden_dim, dropout)
            if self.note_pooling == "attention":
                self.note_scorer = ScalarAttention(self.embedding_dim, hidden_dim, dropout)
            else:
                self.note_scorer = None
            self.note_scorers = None
            self.classifiers = None
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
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

    def encode_note(
        self, tokenizer, note_text, device, max_length: int, overlap: int,
        chunk_batch_size: int, max_chunks_per_note: int,
    ):
        text = str(note_text).strip()
        if not text:
            return None

        chunks = chunk_text(text, tokenizer, max_length=max_length, overlap=overlap)
        if len(chunks) == 0:
            return None

        if max_chunks_per_note > 0:
            chunks = chunks[:max_chunks_per_note]

        chunk_embeddings = self.encode_chunks(
            tokenizer, chunks, device, max_length, chunk_batch_size,
        )  # (C, D)

        if self.attention_mode == "per_label":
            chunk_logits = self.chunk_scorer(chunk_embeddings)  # (C, L)
            chunk_weights = torch.softmax(chunk_logits, dim=0)  # (C, L)
            # Per-label note embedding: (L, D)
            return torch.einsum("cl,cd->ld", chunk_weights, chunk_embeddings)

        chunk_logits = self.chunk_scorer(chunk_embeddings)  # (C,)
        chunk_weights = torch.softmax(chunk_logits, dim=0)
        # Single shared note embedding: (D,)
        return (chunk_weights.unsqueeze(1) * chunk_embeddings).sum(dim=0)

    def encode_single_encounter(
        self, tokenizer, note_texts, device, max_length: int, overlap: int,
        chunk_batch_size: int, max_notes_per_encounter: int, max_chunks_per_note: int,
    ):
        note_embeddings = []

        use_notes = note_texts
        if max_notes_per_encounter > 0:
            use_notes = use_notes[:max_notes_per_encounter]

        for note_text in use_notes:
            note_emb = self.encode_note(
                tokenizer=tokenizer, note_text=note_text, device=device,
                max_length=max_length, overlap=overlap,
                chunk_batch_size=chunk_batch_size,
                max_chunks_per_note=max_chunks_per_note,
            )
            if note_emb is not None:
                note_embeddings.append(note_emb)

        if self.attention_mode == "per_label":
            L = self.num_labels
            D = self.embedding_dim
            if len(note_embeddings) == 0:
                encounter_emb = torch.zeros(L, D, dtype=torch.float32, device=device)
            else:
                notes_t = torch.stack(note_embeddings, dim=0)  # (N, L, D)
                if self.note_pooling == "attention":
                    weights_list = []
                    for l, scorer in enumerate(self.note_scorers):
                        logits = scorer(notes_t[:, l, :])  # (N,)
                        weights_list.append(torch.softmax(logits, dim=0))
                    note_weights = torch.stack(weights_list, dim=1)  # (N, L)
                    encounter_emb = torch.einsum(
                        "nl,nld->ld", note_weights, notes_t,
                    )  # (L, D)
                else:
                    encounter_emb = notes_t.mean(dim=0)  # (L, D)

            logits = torch.stack(
                [self.classifiers[l](encounter_emb[l]).squeeze(-1) for l in range(L)],
                dim=0,
            )  # (L,)
            return logits, encounter_emb

        # Shared-attention (legacy) path.
        if len(note_embeddings) == 0:
            encounter_emb = torch.zeros(self.embedding_dim, dtype=torch.float32, device=device)
        else:
            notes_t = torch.stack(note_embeddings, dim=0)
            if self.note_pooling == "attention":
                note_logits = self.note_scorer(notes_t)
                note_weights = torch.softmax(note_logits, dim=0)
                encounter_emb = (note_weights.unsqueeze(1) * notes_t).sum(dim=0)
            else:
                encounter_emb = notes_t.mean(dim=0)

        logits = self.classifier(encounter_emb)  # (3,)
        return logits, encounter_emb


def masked_bce_loss(
    logits: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor,
    head_weights: torch.Tensor, pos_weights: torch.Tensor | None = None,
):
    if pos_weights is None:
        per_elem = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="none",
        )
    else:
        per_elem = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="none", pos_weight=pos_weights,
        )
    masked = per_elem * masks
    denom = masks.sum(dim=0).clamp_min(1.0)
    per_head = masked.sum(dim=0) / denom
    return (per_head * head_weights).sum(), per_head.detach()


def _safe_auc(y_true, y_prob):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_prob))


def _safe_ap(y_true, y_prob):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    if len(y_true) == 0 or y_true.sum() == 0:
        return np.nan
    return float(average_precision_score(y_true, y_prob))


@torch.no_grad()
def evaluate(model, tokenizer, loader, criterion_kwargs, device, args):
    model.eval()
    losses = []
    ys = {k: [] for k in LABEL_KEYS}
    ms = {k: [] for k in LABEL_KEYS}
    probs = {k: [] for k in LABEL_KEYS}

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        logits_list = []; y_list = []; m_list = []
        for sample in batch:
            logits, _ = model.encode_single_encounter(
                tokenizer=tokenizer,
                note_texts=sample["note_texts"],
                device=device,
                max_length=args.max_length,
                overlap=args.overlap,
                chunk_batch_size=args.chunk_batch_size,
                max_notes_per_encounter=args.max_notes_per_encounter,
                max_chunks_per_note=args.max_chunks_per_note,
            )
            logits_list.append(logits)
            y_list.append([sample["y1"], sample["y2"], sample["y3"]])
            m_list.append([sample["m1"], sample["m2"], sample["m3"]])

        logits_t = torch.stack(logits_list)
        labels_t = torch.tensor(y_list, dtype=torch.float32, device=device)
        masks_t = torch.tensor(m_list, dtype=torch.float32, device=device)

        loss, _ = masked_bce_loss(logits_t, labels_t, masks_t, **criterion_kwargs)
        losses.append(loss.item())

        prob_np = torch.sigmoid(logits_t).detach().cpu().numpy()
        for i, k in enumerate(LABEL_KEYS):
            probs[k].extend(prob_np[:, i].tolist())
            ys[k].extend([int(row[i]) for row in y_list])
            ms[k].extend([float(row[i]) for row in m_list])

    metrics = {"loss": float(np.mean(losses)) if losses else np.nan}
    aucs = {}
    for k in LABEL_KEYS:
        y = np.array(ys[k]); p = np.array(probs[k]); m = np.array(ms[k]) == 1
        aucs[k] = _safe_auc(y[m], p[m])
        metrics[f"{k}_auc"] = aucs[k]
        metrics[f"{k}_ap"] = _safe_ap(y[m], p[m])
        metrics[f"{k}_n"] = int(m.sum())
        metrics[f"{k}_pos"] = int(y[m].sum())

    valid = [v for v in aucs.values() if not np.isnan(v)]
    metrics["mean_auc"] = float(np.mean(valid)) if valid else np.nan

    y1 = np.array(ys["y1"]); p1 = np.array(probs["y1"])
    pred1 = (p1 >= 0.5).astype(int)
    metrics["y1_f1"] = float(f1_score(y1, pred1, zero_division=0))
    metrics["y1_precision"] = float(precision_score(y1, pred1, zero_division=0))
    metrics["y1_recall"] = float(recall_score(y1, pred1, zero_division=0))
    metrics["y1_accuracy"] = float(accuracy_score(y1, pred1))
    return metrics


def _joint_group(y1, y2, y3):
    if y1 == 0:
        return 0
    if y2 == 0:
        return 1
    if y3 == 0:
        return 2
    return 3


def build_data(project_root: Path, args):
    notes_filename = getattr(args, "notes_filename", "notes_cleaned.csv")
    notes_path = project_root / "data" / "processed" / "clean" / notes_filename
    labels_path = project_root / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv"

    df_notes = pd.read_csv(str(notes_path))
    df_notes = df_notes[["PATID", "PATENCCSNID", "NOTE_FULL_TEXT_CLEAN"]].copy()
    df_notes = df_notes.dropna(subset=["NOTE_FULL_TEXT_CLEAN"])
    df_notes["NOTE_FULL_TEXT_CLEAN"] = df_notes["NOTE_FULL_TEXT_CLEAN"].astype(str)
    df_notes = df_notes[df_notes["NOTE_FULL_TEXT_CLEAN"].str.strip() != ""]

    df_labels = pd.read_csv(str(labels_path))
    df_labels = df_labels[df_labels["GT1_Text_Opioid_Related"].isin(["Yes", "No"])].copy()
    df_labels["y1"] = df_labels["GT1_Text_Opioid_Related"].map({"Yes": 1, "No": 0}).astype(int)

    y2_val = df_labels["GT1_Text_Opioid_Overdose"].map({"Yes": 1, "No": 0})
    df_labels["y2"] = y2_val.fillna(0).astype(int)
    df_labels["m2"] = ((df_labels["y1"] == 1) & y2_val.notna()).astype(int)

    y3_val = df_labels["GT1_Text_Opioid_Intentionality"].map({
        "Intentional/likely intentional": 1,
        "Unintentional/likely unintentional": 0,
    })
    df_labels["y3"] = y3_val.fillna(0).astype(int)
    df_labels["m3"] = ((df_labels["m2"] == 1) & (df_labels["y2"] == 1)
                      & y3_val.notna()).astype(int)
    df_labels["m1"] = 1

    df_notes["PATENCCSNID"] = df_notes["PATENCCSNID"].astype(str)
    df_labels["CSN"] = df_labels["CSN"].astype(str)

    df_notes_labeled = df_notes.merge(
        df_labels[["CSN", "y1", "y2", "y3", "m1", "m2", "m3"]],
        left_on="PATENCCSNID", right_on="CSN", how="inner",
    )

    df_encounters = (
        df_notes_labeled.groupby(
            ["PATID", "PATENCCSNID", "y1", "y2", "y3", "m1", "m2", "m3"],
            as_index=False,
        )["NOTE_FULL_TEXT_CLEAN"]
        .apply(list)
        .rename(columns={"NOTE_FULL_TEXT_CLEAN": "note_texts"})
    )

    df_encounters["group_id"] = df_encounters.apply(
        lambda r: _joint_group(int(r["y1"]), int(r["y2"]), int(r["y3"])), axis=1
    ).astype(int)

    if args.max_encounters > 0:
        pieces = []
        for g in sorted(df_encounters["group_id"].unique()):
            sub = df_encounters[df_encounters["group_id"] == g]
            take = max(1, args.max_encounters // 4)
            pieces.append(sub.sample(min(len(sub), take), random_state=args.random_state))
        df_encounters = pd.concat(pieces, axis=0).sample(
            frac=1.0, random_state=args.random_state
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
        # Per-label pooling returns (num_labels, D); flatten to (num_labels*D,).
        # Shared pooling returns (D,).
        emb_np = encounter_emb.detach().cpu().numpy().reshape(-1)
        rows.append(
            {
                "PATID": row["PATID"],
                "PATENCCSNID": row["PATENCCSNID"],
                "num_notes": int(len(row["note_texts"])),
                "encounter_embedding": emb_np.tolist(),
            }
        )

    pd.DataFrame(rows).to_parquet(str(output_file), index=False, engine="pyarrow")


def _stratify_labels(df):
    counts = df["group_id"].value_counts()
    rare = counts[counts < 2].index.tolist()
    if not rare:
        return df["group_id"].values
    fallback = counts.idxmax()
    return df["group_id"].where(~df["group_id"].isin(rare), fallback).values


def _compute_pos_weights(train_df, device):
    weights = []
    for i, key in enumerate(LABEL_KEYS):
        mask_col = f"m{i + 1}"
        sub = train_df[train_df[mask_col] == 1]
        pos = float((sub[key] == 1).sum())
        neg = float((sub[key] == 0).sum())
        w = (neg / max(pos, 1.0)) if pos > 0 else 1.0
        weights.append(max(1.0, min(w, 20.0)))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_setting(
    train_df, test_df, model_path: Path, device, run_args, note_pooling: str, trial=None,
):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = HierarchicalAttentionMultiLabelFineTuner(
        model_path=model_path,
        hidden_dim=run_args.hidden_dim,
        dropout=run_args.dropout,
        note_pooling=note_pooling,
        num_labels=len(LABEL_KEYS),
        attention_mode=getattr(run_args, "attention_mode", "per_label"),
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

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=run_args.lr, weight_decay=run_args.weight_decay,
    )

    head_weights = torch.tensor(
        [run_args.loss_weight_y1, run_args.loss_weight_y2, run_args.loss_weight_y3],
        dtype=torch.float32, device=device,
    )
    pos_weights = _compute_pos_weights(train_df, device) if run_args.auto_pos_weight else None
    criterion_kwargs = {"head_weights": head_weights, "pos_weights": pos_weights}

    history = []
    best_score = -1.0
    best_state_dict = None

    for epoch in range(1, run_args.epochs + 1):
        model.train()
        train_losses = []
        train_probs = {k: [] for k in LABEL_KEYS}
        train_y = {k: [] for k in LABEL_KEYS}
        train_m = {k: [] for k in LABEL_KEYS}

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{run_args.epochs}"):
            logits_list = []; y_list = []; m_list = []
            for sample in batch:
                logits, _ = model.encode_single_encounter(
                    tokenizer=tokenizer,
                    note_texts=sample["note_texts"],
                    device=device,
                    max_length=run_args.max_length,
                    overlap=run_args.overlap,
                    chunk_batch_size=run_args.chunk_batch_size,
                    max_notes_per_encounter=run_args.max_notes_per_encounter,
                    max_chunks_per_note=run_args.max_chunks_per_note,
                )
                logits_list.append(logits)
                y_list.append([sample["y1"], sample["y2"], sample["y3"]])
                m_list.append([sample["m1"], sample["m2"], sample["m3"]])

            logits_t = torch.stack(logits_list)
            labels_t = torch.tensor(y_list, dtype=torch.float32, device=device)
            masks_t = torch.tensor(m_list, dtype=torch.float32, device=device)

            loss, _ = masked_bce_loss(logits_t, labels_t, masks_t, **criterion_kwargs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            prob_np = torch.sigmoid(logits_t).detach().cpu().numpy()
            for i, k in enumerate(LABEL_KEYS):
                train_probs[k].extend(prob_np[:, i].tolist())
                train_y[k].extend([int(row[i]) for row in y_list])
                train_m[k].extend([float(row[i]) for row in m_list])

        train_metric_row = {"loss": float(np.mean(train_losses))}
        for k in LABEL_KEYS:
            y = np.array(train_y[k]); p = np.array(train_probs[k]); m = np.array(train_m[k]) == 1
            train_metric_row[f"{k}_auc"] = _safe_auc(y[m], p[m])

        test_metrics = evaluate(model, tokenizer, test_loader, criterion_kwargs, device, run_args)

        row = {
            "epoch": epoch,
            "train_loss": train_metric_row["loss"],
            "train_y1_auc": train_metric_row["y1_auc"],
            "train_y2_auc": train_metric_row["y2_auc"],
            "train_y3_auc": train_metric_row["y3_auc"],
            "test_loss": test_metrics["loss"],
            "test_y1_auc": test_metrics["y1_auc"],
            "test_y2_auc": test_metrics["y2_auc"],
            "test_y3_auc": test_metrics["y3_auc"],
            "test_y1_ap": test_metrics["y1_ap"],
            "test_y2_ap": test_metrics["y2_ap"],
            "test_y3_ap": test_metrics["y3_ap"],
            "test_mean_auc": test_metrics["mean_auc"],
            "test_y1_f1": test_metrics["y1_f1"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"loss={row['train_loss']:.4f} | "
            f"test_y1_auc={row['test_y1_auc']:.4f} "
            f"y2_auc={row['test_y2_auc']:.4f} "
            f"y3_auc={row['test_y3_auc']:.4f} "
            f"mean={row['test_mean_auc']:.4f}"
        )

        selection_score = row["test_mean_auc"] if not np.isnan(row["test_mean_auc"]) \
            else row["test_y1_auc"]
        if not np.isnan(selection_score) and selection_score > best_score:
            best_score = selection_score
            best_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        if trial is not None:
            trial_value = float(selection_score) if not np.isnan(selection_score) else 0.0
            trial.report(trial_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned("Pruned by Optuna based on mean multi-label AUC.")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "history": history,
        "best_score": float(best_score),
    }


def main():
    args = parse_args()
    set_seed(args.random_state)
    # Enables autotuner for repeated same-shape convs; safe here (variable-length inputs are chunked at fixed max_length).
    torch.backends.cudnn.benchmark = True

    note_pooling = "attention"

    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent.parent

    model_path = project_root / "models" / "ClinicalBERT"
    finetune_root_name = f"clinicalbert_finetune{args.output_suffix}"
    output_dir = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / finetune_root_name
        / args.variant
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"End-to-End Fine-Tuning ({args.variant}, MULTI-LABEL)")
    print("=" * 80)
    print(f"Model path : {model_path}")
    print(f"Notes file : {args.notes_filename}")
    print(f"Output dir : {output_dir}")
    print(f"Attention mode: {args.attention_mode}")
    print(f"Precision: {args.precision}")
    print(f"Gradient checkpointing: {args.gradient_checkpointing}")

    df_encounters = build_data(project_root, args)

    print(f"Total labeled encounters used: {len(df_encounters)}")
    print("Joint group distribution:")
    print(df_encounters["group_id"].value_counts().sort_index().to_dict())
    print(
        "Positives per head — "
        f"Y1={int((df_encounters['y1'] == 1).sum())} / {len(df_encounters)}, "
        f"Y2={int(((df_encounters['m2'] == 1) & (df_encounters['y2'] == 1)).sum())}"
        f" / {int((df_encounters['m2'] == 1).sum())}, "
        f"Y3={int(((df_encounters['m3'] == 1) & (df_encounters['y3'] == 1)).sum())}"
        f" / {int((df_encounters['m3'] == 1).sum())}"
    )

    strat = _stratify_labels(df_encounters)
    train_df, test_df = train_test_split(
        df_encounters,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=strat,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"Train encounters: {len(train_df)}")
    print(f"Test encounters : {len(test_df)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    optuna_info = None
    if args.use_optuna:
        optuna_dir = output_dir / "optuna"
        optuna_dir.mkdir(parents=True, exist_ok=True)

        storage = args.optuna_storage.strip()
        if not storage:
            storage = f"sqlite:///{(optuna_dir / 'study.db').resolve()}"

        study_name = f"{args.optuna_study_name}_{args.variant}"

        print("\n" + "=" * 80)
        print("Starting Optuna tuning")
        print(f"Study: {study_name}")
        print(f"Storage: {storage}")
        print(f"Trials: {args.optuna_trials}, timeout: {args.optuna_timeout}s")
        print("=" * 80)

        tune_base = argparse.Namespace(**vars(args))
        tune_base.epochs = args.tune_epochs

        sampler = optuna.samplers.TPESampler(seed=args.random_state)
        study = optuna.create_study(
            study_name=study_name,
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
            tune_args.hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 192, 256])
            tune_args.chunk_batch_size = trial.suggest_categorical("chunk_batch_size", [2, 4, 8, 12, 16])
            tune_args.loss_weight_y1 = trial.suggest_float("loss_weight_y1", 0.5, 2.0)
            tune_args.loss_weight_y2 = trial.suggest_float("loss_weight_y2", 0.5, 2.0)
            tune_args.loss_weight_y3 = trial.suggest_float("loss_weight_y3", 0.5, 2.0)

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
                    note_pooling=note_pooling,
                    trial=trial,
                )
                score = run_result["best_score"]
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
            args.hidden_dim = int(best_params.get("hidden_dim", args.hidden_dim))
            args.chunk_batch_size = int(best_params.get("chunk_batch_size", args.chunk_batch_size))
            args.loss_weight_y1 = float(best_params.get("loss_weight_y1", args.loss_weight_y1))
            args.loss_weight_y2 = float(best_params.get("loss_weight_y2", args.loss_weight_y2))
            args.loss_weight_y3 = float(best_params.get("loss_weight_y3", args.loss_weight_y3))
            if "max_notes_per_encounter" in best_params:
                args.max_notes_per_encounter = int(best_params["max_notes_per_encounter"])
            if "max_chunks_per_note" in best_params:
                args.max_chunks_per_note = int(best_params["max_chunks_per_note"])

            optuna_info = {
                "study_name": study_name,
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
        note_pooling=note_pooling,
    )

    model = run_result["model"]
    tokenizer = run_result["tokenizer"]
    history = run_result["history"]
    best_score = run_result["best_score"]

    history_df = pd.DataFrame(history)
    history_file = output_dir / "training_history.csv"
    history_df.to_csv(history_file, index=False)

    model_file = output_dir / f"finetuned_model_{args.variant}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "best_mean_auc": float(best_score),
            "args": vars(args),
        },
        model_file,
    )

    emb_train_file = output_dir / f"encounter_embeddings_{args.variant}_finetuned_train.parquet"
    emb_test_file = output_dir / f"encounter_embeddings_{args.variant}_finetuned_test.parquet"

    export_encounter_embeddings(model, tokenizer, train_df, device, args, emb_train_file)
    export_encounter_embeddings(model, tokenizer, test_df, device, args, emb_test_file)

    summary = {
        "setting": f"end_to_end_finetune_{args.variant}_multilabel",
        "n_encounters_total": int(len(df_encounters)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "best_mean_auc": float(best_score),
        "optuna": optuna_info,
        "output_files": {
            "history": str(history_file),
            "model": str(model_file),
            "train_embeddings": str(emb_train_file),
            "test_embeddings": str(emb_test_file),
        },
        "args": vars(args),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))

    print("\nDone.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
