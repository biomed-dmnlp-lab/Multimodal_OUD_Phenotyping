# ============================================================================
# Chunk Pooling + Attention Training
# Keep only:
# 1) mean note embedding (baseline mean->mean path)
# 2) chunk-attention note embedding (for attention experiments)
# ============================================================================

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm


class ScalarAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HierarchicalAttentionClassifier(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.chunk_scorer = ScalarAttention(embedding_dim, hidden_dim, dropout)
        self.note_scorer = ScalarAttention(embedding_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_note(self, chunk_embeddings: torch.Tensor):
        chunk_logits = self.chunk_scorer(chunk_embeddings)
        chunk_weights = torch.softmax(chunk_logits, dim=0)
        note_embedding = (chunk_weights.unsqueeze(1) * chunk_embeddings).sum(dim=0)
        return note_embedding, chunk_weights

    def encode_encounter(self, note_embeddings: torch.Tensor):
        note_logits = self.note_scorer(note_embeddings)
        note_weights = torch.softmax(note_logits, dim=0)
        encounter_embedding = (note_weights.unsqueeze(1) * note_embeddings).sum(dim=0)
        return encounter_embedding, note_weights

    def forward(self, encounter_note_chunks):
        note_embeddings = []
        for note_chunks in encounter_note_chunks:
            note_emb, _ = self.encode_note(note_chunks)
            note_embeddings.append(note_emb)

        note_embeddings = torch.stack(note_embeddings, dim=0)
        encounter_embedding, _ = self.encode_encounter(note_embeddings)
        logit = self.classifier(encounter_embedding).squeeze(-1)
        return logit


def parse_args():
    parser = argparse.ArgumentParser(description="Chunk pooling with integrated attention training")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-suffix", type=str, default="",
                        help="Suffix appended to clinicalbert_pretrained dir name for I/O")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_hierarchy(df_chunks: pd.DataFrame):
    note_id_cols = ["PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_TYPE2"]
    note_to_chunks = {}
    encounter_to_notes = defaultdict(list)

    grouped_notes = df_chunks.sort_values("chunk_index").groupby(note_id_cols, sort=False)
    for note_id, group in tqdm(grouped_notes, desc="Building note tensors", total=len(grouped_notes)):
        arr = np.asarray(group["chunk_features"].tolist(), dtype=np.float32)
        note_to_chunks[note_id] = arr
        encounter_to_notes[(note_id[0], note_id[1])].append(note_id)

    return note_to_chunks, encounter_to_notes


def prepare_labeled_encounters(encounter_to_notes, df_labels: pd.DataFrame):
    df_labels = df_labels.copy()
    df_labels = df_labels[df_labels["GT1_Text_Opioid_Related"].isin(["Yes", "No"])].copy()
    df_labels["label"] = df_labels["GT1_Text_Opioid_Related"].map({"Yes": 1, "No": 0}).astype(int)
    label_map = dict(zip(df_labels["CSN"], df_labels["label"]))

    encounter_ids = []
    y = []
    for encounter_id in encounter_to_notes.keys():
        csn = encounter_id[1]
        if csn in label_map:
            encounter_ids.append(encounter_id)
            y.append(label_map[csn])

    return encounter_ids, np.array(y, dtype=np.int64)


def train_one_epoch(model, encounter_ids, y, note_to_chunks, encounter_to_notes, optimizer, criterion, device):
    model.train()
    order = np.arange(len(encounter_ids))
    np.random.shuffle(order)

    probs = []
    targets = []
    losses = []

    for idx in order:
        encounter_id = encounter_ids[idx]
        target = float(y[idx])

        encounter_note_chunks = []
        for note_id in encounter_to_notes[encounter_id]:
            x = torch.tensor(note_to_chunks[note_id], dtype=torch.float32, device=device)
            encounter_note_chunks.append(x)

        logit = model(encounter_note_chunks).view(1)
        y_t = torch.tensor([target], dtype=torch.float32, device=device)
        loss = criterion(logit, y_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        probs.append(float(torch.sigmoid(logit).detach().cpu().numpy()[0]))
        targets.append(int(target))

    auc = roc_auc_score(targets, probs) if len(set(targets)) > 1 else np.nan
    return float(np.mean(losses)), float(auc)


@torch.no_grad()
def evaluate(model, encounter_ids, y, note_to_chunks, encounter_to_notes, criterion, device):
    model.eval()
    probs = []
    targets = []
    losses = []

    for idx in range(len(encounter_ids)):
        encounter_id = encounter_ids[idx]
        target = float(y[idx])

        encounter_note_chunks = []
        for note_id in encounter_to_notes[encounter_id]:
            x = torch.tensor(note_to_chunks[note_id], dtype=torch.float32, device=device)
            encounter_note_chunks.append(x)

        logit = model(encounter_note_chunks).view(1)
        y_t = torch.tensor([target], dtype=torch.float32, device=device)
        loss = criterion(logit, y_t)
        losses.append(loss.item())

        probs.append(float(torch.sigmoid(logit).detach().cpu().numpy()[0]))
        targets.append(int(target))

    auc = roc_auc_score(targets, probs) if len(set(targets)) > 1 else np.nan
    return float(np.mean(losses)), float(auc)


def main():
    args = parse_args()
    set_seed(args.random_state)

    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent.parent

    base_family = f"clinicalbert_pretrained{args.output_suffix}"
    chunk_embedding_path = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / base_family
        / "chunk"
        / "clinical_notes_chunk_embeddings.parquet"
    )
    labels_path = project_root / "data" / "processed" / "ground truth" / "HEAL_ground_truth.csv"

    pooled_output_path = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / base_family
        / "pooled"
    )
    attention_output_path = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / base_family
        / "attention"
    )
    model_output_path = attention_output_path / "model"

    pooled_output_path.mkdir(parents=True, exist_ok=True)
    attention_output_path.mkdir(parents=True, exist_ok=True)
    model_output_path.mkdir(parents=True, exist_ok=True)

    print(f"Input path: {chunk_embedding_path}")
    print(f"Labels path: {labels_path}")

    print("\nLoading chunk embeddings...")
    df_chunks = pd.read_parquet(str(chunk_embedding_path))
    print(f"Loaded {len(df_chunks)} chunks")

    note_to_chunks, encounter_to_notes = build_hierarchy(df_chunks)
    emb_dim = int(np.asarray(next(iter(note_to_chunks.values()))).shape[1])

    print("\nSaving mean note embeddings (baseline path)...")
    note_id_cols = ["PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_TYPE2"]
    mean_records = []
    grouped_notes = df_chunks.sort_values("chunk_index").groupby(note_id_cols, sort=False)
    for note_id, group in tqdm(grouped_notes, desc="Mean note pooling", total=len(grouped_notes)):
        x = np.asarray(group["chunk_features"].tolist(), dtype=np.float32)
        mean_records.append(
            {
                "PATID": note_id[0],
                "PATENCCSNID": note_id[1],
                "NOTE_ENC_DATE": note_id[2],
                "NOTE_TYPE2": note_id[3],
                "num_chunks": int(len(group)),
                "note_embedding": np.mean(x, axis=0).tolist(),
            }
        )

    df_note_mean = pd.DataFrame(mean_records)
    note_mean_file = pooled_output_path / "note_embeddings_mean.parquet"
    df_note_mean.to_parquet(str(note_mean_file), index=False, engine="pyarrow")

    print("\nTraining hierarchical attention model (used later for full/chunk attention variants)...")
    df_labels = pd.read_csv(labels_path, usecols=["CSN", "GT1_Text_Opioid_Related"])
    encounter_ids, y = prepare_labeled_encounters(encounter_to_notes, df_labels)

    train_ids, test_ids, y_train, y_test = train_test_split(
        encounter_ids,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HierarchicalAttentionClassifier(
        embedding_dim=emb_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    history = []
    best_state = None
    best_auc = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_auc = train_one_epoch(
            model, train_ids, y_train, note_to_chunks, encounter_to_notes, optimizer, criterion, device
        )
        val_loss, val_auc = evaluate(
            model, test_ids, y_test, note_to_chunks, encounter_to_notes, criterion, device
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_auc": train_auc,
                "test_loss": val_loss,
                "test_auc": val_auc,
            }
        )
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} train_auc={train_auc:.4f} "
            f"| test_loss={val_loss:.4f} test_auc={val_auc:.4f}"
        )

        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc = val_auc
            best_state = {
                "model_state_dict": model.state_dict(),
                "config": {
                    "embedding_dim": emb_dim,
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                },
                "split": {
                    "train_encounter_ids": train_ids,
                    "test_encounter_ids": test_ids,
                    "y_train": y_train.tolist(),
                    "y_test": y_test.tolist(),
                    "random_state": args.random_state,
                    "test_size": args.test_size,
                },
                "best_test_auc": float(best_auc),
            }

    if best_state is None:
        best_state = {
            "model_state_dict": model.state_dict(),
            "config": {
                "embedding_dim": emb_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            },
            "split": {
                "train_encounter_ids": train_ids,
                "test_encounter_ids": test_ids,
                "y_train": y_train.tolist(),
                "y_test": y_test.tolist(),
                "random_state": args.random_state,
                "test_size": args.test_size,
            },
            "best_test_auc": float("nan"),
        }

    ckpt_file = model_output_path / "attention_hierarchical_best.pt"
    torch.save(best_state, ckpt_file)

    history_file = model_output_path / "attention_training_history.csv"
    pd.DataFrame(history).to_csv(history_file, index=False)

    print("\nExporting chunk-attention note embeddings...")
    model.load_state_dict(best_state["model_state_dict"])
    model.eval()

    chunk_att_records = []
    chunk_weight_records = []
    for note_id, group in tqdm(grouped_notes, desc="Chunk-attention note pooling", total=len(grouped_notes)):
        x_np = np.asarray(group["chunk_features"].tolist(), dtype=np.float32)
        x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
        with torch.no_grad():
            note_emb_t, chunk_w_t = model.encode_note(x_t)

        note_emb = note_emb_t.detach().cpu().numpy()
        chunk_w = chunk_w_t.detach().cpu().numpy()

        chunk_att_records.append(
            {
                "PATID": note_id[0],
                "PATENCCSNID": note_id[1],
                "NOTE_ENC_DATE": note_id[2],
                "NOTE_TYPE2": note_id[3],
                "num_chunks": int(len(group)),
                "note_embedding": note_emb.tolist(),
            }
        )

        for row_idx, chunk_row in enumerate(group.itertuples(index=False)):
            chunk_weight_records.append(
                {
                    "PATID": note_id[0],
                    "PATENCCSNID": note_id[1],
                    "NOTE_ENC_DATE": note_id[2],
                    "NOTE_TYPE2": note_id[3],
                    "chunk_index": int(chunk_row.chunk_index),
                    "chunk_attention_weight": float(chunk_w[row_idx]),
                }
            )

    df_note_chunk_att = pd.DataFrame(chunk_att_records)
    note_chunk_att_file = pooled_output_path / "note_embeddings_chunk_attention.parquet"
    df_note_chunk_att.to_parquet(str(note_chunk_att_file), index=False, engine="pyarrow")

    df_chunk_weights = pd.DataFrame(chunk_weight_records)
    chunk_weight_file = attention_output_path / "chunk_attention_weights.parquet"
    df_chunk_weights.to_parquet(str(chunk_weight_file), index=False, engine="pyarrow")

    metadata = {
        "baseline_policy": "mean_mean is fixed baseline and preserved",
        "saved_note_embeddings": {
            "note_mean": str(note_mean_file),
            "note_chunk_attention": str(note_chunk_att_file),
        },
        "saved_attention_artifacts": {
            "checkpoint": str(ckpt_file),
            "chunk_attention_weights": str(chunk_weight_file),
            "history": str(history_file),
        },
        "n_chunks": int(len(df_chunks)),
        "n_notes": int(len(df_note_mean)),
        "embedding_dim": emb_dim,
        "best_test_auc": float(best_state["best_test_auc"]),
    }
    metadata_file = attention_output_path / "chunk_pooling_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2))

    print("\n" + "=" * 80)
    print("Done: kept mean note baseline and chunk-attention note outputs only")
    print(f"Mean notes: {note_mean_file}")
    print(f"Chunk-attention notes: {note_chunk_att_file}")
    print(f"Checkpoint: {ckpt_file}")
    print(f"Metadata: {metadata_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
