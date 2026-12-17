# ============================================================================
# Encounter Pooling (Simplified)
# Keep only:
# 1) mean->mean baseline
# 2) chunk-attention + note-mean
# 3) full attention (chunk-attention + note-attention)
# ============================================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm


def load_trusted_checkpoint(ckpt_path: Path):
    try:
        return torch.load(str(ckpt_path), map_location="cpu")
    except Exception as exc:
        msg = str(exc)
        if "Weights only load failed" not in msg:
            raise
        print("[Info] Falling back to trusted checkpoint load (weights_only=False).")
        try:
            return torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(str(ckpt_path), map_location="cpu")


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


class NoteAttentionEncoder(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.note_scorer = ScalarAttention(embedding_dim, hidden_dim, dropout)

    def encode_encounter(self, note_embeddings: torch.Tensor):
        note_logits = self.note_scorer(note_embeddings)
        note_weights = torch.softmax(note_logits, dim=0)
        encounter_embedding = (note_weights.unsqueeze(1) * note_embeddings).sum(dim=0)
        return encounter_embedding, note_weights


def pool_mean(df_notes: pd.DataFrame):
    records = []
    grouped = df_notes.groupby(["PATID", "PATENCCSNID"], sort=False)
    for (patid, csn), g in tqdm(grouped, desc="Mean encounter pooling", total=len(grouped)):
        note_mat = np.asarray(g["note_embedding"].tolist(), dtype=np.float32)
        records.append(
            {
                "PATID": patid,
                "PATENCCSNID": csn,
                "num_notes": int(len(g)),
                "total_chunks": int(g["num_chunks"].sum()),
                "encounter_embedding": np.mean(note_mat, axis=0).tolist(),
            }
        )
    return pd.DataFrame(records)


@torch.no_grad()
def pool_note_attention(df_notes: pd.DataFrame, encoder: NoteAttentionEncoder):
    encounter_records = []
    note_weight_records = []

    grouped = df_notes.groupby(["PATID", "PATENCCSNID"], sort=False)
    for (patid, csn), g in tqdm(grouped, desc="Note-attention encounter pooling", total=len(grouped)):
        note_mat = np.asarray(g["note_embedding"].tolist(), dtype=np.float32)
        x = torch.tensor(note_mat, dtype=torch.float32)
        enc_emb_t, note_w_t = encoder.encode_encounter(x)

        enc_emb = enc_emb_t.detach().cpu().numpy()
        note_w = note_w_t.detach().cpu().numpy()

        encounter_records.append(
            {
                "PATID": patid,
                "PATENCCSNID": csn,
                "num_notes": int(len(g)),
                "total_chunks": int(g["num_chunks"].sum()),
                "encounter_embedding": enc_emb.tolist(),
                "note_attention_entropy": float(-(note_w * np.log(note_w + 1e-12)).sum()),
            }
        )

        for row_idx, row in enumerate(g.itertuples(index=False)):
            note_weight_records.append(
                {
                    "PATID": row.PATID,
                    "PATENCCSNID": row.PATENCCSNID,
                    "NOTE_ENC_DATE": row.NOTE_ENC_DATE,
                    "NOTE_TYPE2": row.NOTE_TYPE2,
                    "num_chunks": int(row.num_chunks),
                    "note_attention_weight": float(note_w[row_idx]),
                }
            )

    return pd.DataFrame(encounter_records), pd.DataFrame(note_weight_records)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Encounter pooling")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="Suffix appended to clinicalbert_pretrained dir name for I/O")
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent.parent

    base_family = f"clinicalbert_pretrained{args.output_suffix}"
    pooled_dir = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / base_family
        / "pooled"
    )
    attention_dir = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / base_family
        / "attention"
    )
    model_dir = attention_dir / "model"
    encounter_dir = (
        project_root
        / "data"
        / "processed"
        / "feature"
        / "note_embedding"
        / base_family
        / "encounter_level"
    )
    encounter_dir.mkdir(parents=True, exist_ok=True)

    note_mean_path = pooled_dir / "note_embeddings_mean.parquet"
    note_chunk_att_path = pooled_dir / "note_embeddings_chunk_attention.parquet"
    ckpt_path = model_dir / "attention_hierarchical_best.pt"

    print(f"Input note mean: {note_mean_path}")
    print(f"Input note chunk-attention: {note_chunk_att_path}")
    print(f"Checkpoint: {ckpt_path}")

    df_note_mean = pd.read_parquet(str(note_mean_path))
    df_note_chunk_att = pd.read_parquet(str(note_chunk_att_path))

    print("\nGenerating mean->mean baseline encounter embeddings...")
    df_enc_mean_mean = pool_mean(df_note_mean)
    out_mean_mean = encounter_dir / "encounter_embeddings_mean_mean.parquet"
    df_enc_mean_mean.to_parquet(str(out_mean_mean), index=False, engine="pyarrow")

    print("\nGenerating chunk-attention + note-mean encounter embeddings...")
    df_enc_chunk_att = pool_mean(df_note_chunk_att)
    out_chunk_att = encounter_dir / "encounter_embeddings_chunk_attention.parquet"
    df_enc_chunk_att.to_parquet(str(out_chunk_att), index=False, engine="pyarrow")

    print("\nGenerating full attention encounter embeddings...")
    checkpoint = load_trusted_checkpoint(ckpt_path)
    cfg = checkpoint["config"]

    encoder = NoteAttentionEncoder(
        embedding_dim=int(cfg["embedding_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
    )
    state = checkpoint["model_state_dict"]
    note_state = {k: v for k, v in state.items() if k.startswith("note_scorer.")}
    encoder.load_state_dict(note_state, strict=True)
    encoder.eval()

    df_enc_full_att, df_note_weights = pool_note_attention(df_note_chunk_att, encoder)
    out_full_att = encounter_dir / "encounter_embeddings_attention.parquet"
    out_note_weights = attention_dir / "note_attention_weights.parquet"
    df_enc_full_att.to_parquet(str(out_full_att), index=False, engine="pyarrow")
    df_note_weights.to_parquet(str(out_note_weights), index=False, engine="pyarrow")

    metadata = {
        "kept_variants": [
            "encounter_embeddings_mean_mean.parquet",
            "encounter_embeddings_chunk_attention.parquet",
            "encounter_embeddings_attention.parquet",
        ],
        "baseline_policy": "mean_mean is fixed baseline and preserved",
        "outputs": {
            "mean_mean": str(out_mean_mean),
            "chunk_attention": str(out_chunk_att),
            "full_attention": str(out_full_att),
            "note_attention_weights": str(out_note_weights),
        },
        "n_encounters": {
            "mean_mean": int(len(df_enc_mean_mean)),
            "chunk_attention": int(len(df_enc_chunk_att)),
            "full_attention": int(len(df_enc_full_att)),
        },
    }
    metadata_file = attention_dir / "encounter_pooling_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2))

    print("\n" + "=" * 80)
    print("Done: kept mean_mean baseline + two attention variants only")
    print(f"Baseline: {out_mean_mean}")
    print(f"Chunk attention variant: {out_chunk_att}")
    print(f"Full attention variant: {out_full_att}")
    print(f"Metadata: {metadata_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
