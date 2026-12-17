"""Flat multiclass attention model for cached ClinicalBERT chunks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SharedChunkAttention(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, chunk_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if chunk_embeddings.ndim != 2 or chunk_embeddings.shape[0] == 0:
            raise ValueError("chunk_embeddings must have shape (num_chunks, embedding_dim)")
        scores = self.scorer(chunk_embeddings).squeeze(-1)
        weights = torch.softmax(scores, dim=0)
        embedding = torch.sum(weights.unsqueeze(-1) * chunk_embeddings, dim=0)
        return embedding, weights


class GatedMeanResidual(nn.Module):
    def __init__(self, initial_attention_weight: float = 0.05):
        super().__init__()
        if not 0.0 < initial_attention_weight < 1.0:
            raise ValueError("initial_attention_weight must be between 0 and 1")
        initial_logit = math.log(
            initial_attention_weight / (1.0 - initial_attention_weight)
        )
        self.gate_logit = nn.Parameter(torch.tensor(initial_logit, dtype=torch.float32))

    def forward(self, mean_embedding: torch.Tensor, attention_embedding: torch.Tensor):
        gate = torch.sigmoid(self.gate_logit)
        return (1.0 - gate) * mean_embedding + gate * attention_embedding, gate


class ExternalMulticlassAttentionClassifier(nn.Module):
    """Flat four-class attention model on frozen ClinicalBERT chunk vectors."""

    def __init__(
        self,
        embedding_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        variant: str = "full_attention",
        initial_gate: float = 0.05,
        num_classes: int = 4,
    ):
        super().__init__()
        if variant not in {"mean_mean", "chunk_attention", "full_attention"}:
            raise ValueError(f"Unknown variant: {variant}")
        if num_classes < 3:
            raise ValueError("num_classes must be at least 3")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.variant = variant
        self.num_classes = num_classes
        self.chunk_attention = SharedChunkAttention(embedding_dim, hidden_dim, dropout)

        if variant == "full_attention":
            self.note_key = nn.Linear(embedding_dim, hidden_dim, bias=False)
            self.multiclass_query = nn.Parameter(torch.empty(hidden_dim))
            self.multiclass_residual = GatedMeanResidual(initial_gate)
            nn.init.normal_(self.multiclass_query, mean=0.0, std=0.02)
        else:
            self.note_key = None
            self.multiclass_query = None
            self.multiclass_residual = None

        self.head_dropout = nn.Dropout(dropout)
        self.multiclass_head = nn.Linear(embedding_dim, num_classes)

    def forward(self, encounter_note_chunks: list[torch.Tensor]):
        if not encounter_note_chunks:
            raise ValueError("encounter_note_chunks must contain at least one note")

        note_embeddings = []
        chunk_weights = []
        for chunks in encounter_note_chunks:
            if self.variant == "mean_mean":
                note_embedding = chunks.mean(dim=0)
                weights = torch.full(
                    (chunks.shape[0],),
                    1.0 / chunks.shape[0],
                    dtype=chunks.dtype,
                    device=chunks.device,
                )
            else:
                note_embedding, weights = self.chunk_attention(chunks)
            note_embeddings.append(note_embedding)
            chunk_weights.append(weights)

        notes = torch.stack(note_embeddings, dim=0)
        shared_embedding = notes.mean(dim=0)
        if self.variant == "full_attention":
            note_keys = self.note_key(notes)
            scores = torch.matmul(
                note_keys, self.multiclass_query,
            ) / math.sqrt(self.hidden_dim)
            note_weights = torch.softmax(scores, dim=0)
            attention_embedding = torch.sum(
                note_weights.unsqueeze(-1) * notes, dim=0,
            )
            embedding, gate = self.multiclass_residual(
                shared_embedding, attention_embedding,
            )
        else:
            embedding = shared_embedding
            note_weights = torch.full(
                (notes.shape[0],),
                1.0 / notes.shape[0],
                dtype=notes.dtype,
                device=notes.device,
            )
            gate = torch.zeros((), dtype=notes.dtype, device=notes.device)

        return {
            "logits": self.multiclass_head(self.head_dropout(embedding)),
            "embedding_shared": shared_embedding,
            "embedding_multiclass": embedding,
            "chunk_weights": chunk_weights,
            "multiclass_note_weights": note_weights,
            "multiclass_gate": gate,
        }
