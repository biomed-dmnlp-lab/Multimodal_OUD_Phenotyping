"""External attention models for cached task-adapted ClinicalBERT chunks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SharedChunkAttention(nn.Module):
    """Pool every note with one attention scorer shared across all labels."""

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
        note_embedding = torch.sum(weights.unsqueeze(-1) * chunk_embeddings, dim=0)
        return note_embedding, weights


class GatedMeanResidual(nn.Module):
    """Blend an attention correction into a stable mean representation."""

    def __init__(self, initial_attention_weight: float = 0.05):
        super().__init__()
        if not 0.0 < initial_attention_weight < 1.0:
            raise ValueError("initial_attention_weight must be between 0 and 1")
        initial_logit = math.log(initial_attention_weight / (1.0 - initial_attention_weight))
        self.gate_logit = nn.Parameter(torch.tensor(initial_logit, dtype=torch.float32))

    def forward(self, mean_embedding: torch.Tensor, attention_embedding: torch.Tensor):
        gate = torch.sigmoid(self.gate_logit)
        return (1.0 - gate) * mean_embedding + gate * attention_embedding, gate


class ExternalBinaryAttentionClassifier(nn.Module):
    """Binary Y1 attention model on frozen ClinicalBERT chunk vectors."""

    def __init__(
        self,
        embedding_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        variant: str = "full_attention",
        initial_gate: float = 0.05,
    ):
        super().__init__()
        if variant not in {"mean_mean", "chunk_attention", "full_attention"}:
            raise ValueError(f"Unknown variant: {variant}")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.variant = variant
        self.chunk_attention = SharedChunkAttention(embedding_dim, hidden_dim, dropout)

        if variant == "full_attention":
            self.note_key = nn.Linear(embedding_dim, hidden_dim, bias=False)
            self.y1_query = nn.Parameter(torch.empty(hidden_dim))
            self.y1_residual = GatedMeanResidual(initial_gate)
            nn.init.normal_(self.y1_query, mean=0.0, std=0.02)
        else:
            self.note_key = None
            self.y1_query = None
            self.y1_residual = None

        self.head_dropout = nn.Dropout(dropout)
        self.y1_head = nn.Linear(embedding_dim, 1)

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
            scores = torch.matmul(note_keys, self.y1_query) / math.sqrt(self.hidden_dim)
            y1_note_weights = torch.softmax(scores, dim=0)
            y1_attention = torch.sum(y1_note_weights.unsqueeze(-1) * notes, dim=0)
            y1_embedding, y1_gate = self.y1_residual(shared_embedding, y1_attention)
        else:
            y1_embedding = shared_embedding
            y1_note_weights = torch.full(
                (notes.shape[0],),
                1.0 / notes.shape[0],
                dtype=notes.dtype,
                device=notes.device,
            )
            y1_gate = torch.zeros((), dtype=notes.dtype, device=notes.device)

        return {
            "logits": self.y1_head(self.head_dropout(y1_embedding)).reshape(1),
            "embedding_shared": shared_embedding,
            "embedding_y1": y1_embedding,
            "chunk_weights": chunk_weights,
            "y1_note_weights": y1_note_weights,
            "y1_gate": y1_gate,
        }


class ExternalHierarchicalAttentionClassifier(nn.Module):
    """Train attention and conditional heads on frozen ClinicalBERT chunk vectors.

    ``mean_mean`` uses uniform chunk and note pooling as the stable baseline.
    ``chunk_attention`` uses shared chunk attention followed by note mean.
    ``full_attention`` adds Y1 note attention and Y2 attention conditioned on
    the Y1 representation. Y3 reads the Y2 representation.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        variant: str = "chunk_attention",
        initial_gate: float = 0.05,
    ):
        super().__init__()
        if variant not in {"mean_mean", "chunk_attention", "full_attention"}:
            raise ValueError(f"Unknown variant: {variant}")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.variant = variant
        self.chunk_attention = SharedChunkAttention(embedding_dim, hidden_dim, dropout)

        if variant == "full_attention":
            self.note_key = nn.Linear(embedding_dim, hidden_dim, bias=False)
            self.y1_query = nn.Parameter(torch.empty(hidden_dim))
            self.y2_query = nn.Parameter(torch.empty(hidden_dim))
            self.y2_condition = nn.Linear(embedding_dim, hidden_dim)
            self.y2_query_norm = nn.LayerNorm(hidden_dim)
            self.y1_residual = GatedMeanResidual(initial_gate)
            self.y2_residual = GatedMeanResidual(initial_gate)
            nn.init.normal_(self.y1_query, mean=0.0, std=0.02)
            nn.init.normal_(self.y2_query, mean=0.0, std=0.02)
            nn.init.zeros_(self.y2_condition.weight)
            nn.init.zeros_(self.y2_condition.bias)
        else:
            self.note_key = None
            self.y1_query = None
            self.y2_query = None
            self.y2_condition = None
            self.y2_query_norm = None
            self.y1_residual = None
            self.y2_residual = None

        self.head_dropout = nn.Dropout(dropout)
        self.y1_head = nn.Linear(embedding_dim, 1)
        self.y2_head = nn.Linear(embedding_dim, 1)
        self.y3_head = nn.Linear(embedding_dim, 1)

    @staticmethod
    def _weighted_note_pool(
        note_embeddings: torch.Tensor,
        note_keys: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.matmul(note_keys, query) / math.sqrt(note_keys.shape[-1])
        weights = torch.softmax(scores, dim=0)
        embedding = torch.sum(weights.unsqueeze(-1) * note_embeddings, dim=0)
        return embedding, weights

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

        if self.variant in {"mean_mean", "chunk_attention"}:
            y1_embedding = shared_embedding
            y2_embedding = shared_embedding
            uniform_note_weights = torch.full(
                (notes.shape[0],),
                1.0 / notes.shape[0],
                dtype=notes.dtype,
                device=notes.device,
            )
            y1_note_weights = uniform_note_weights
            y2_note_weights = uniform_note_weights
            y1_gate = torch.zeros((), dtype=notes.dtype, device=notes.device)
            y2_gate = torch.zeros((), dtype=notes.dtype, device=notes.device)
        else:
            note_keys = self.note_key(notes)
            y1_attention, y1_note_weights = self._weighted_note_pool(
                notes, note_keys, self.y1_query,
            )
            y1_embedding, y1_gate = self.y1_residual(shared_embedding, y1_attention)

            y2_conditioned_query = self.y2_query_norm(
                self.y2_query + self.y2_condition(y1_embedding)
            )
            y2_attention, y2_note_weights = self._weighted_note_pool(
                notes, note_keys, y2_conditioned_query,
            )
            y2_embedding, y2_gate = self.y2_residual(shared_embedding, y2_attention)

        logits = torch.stack([
            self.y1_head(self.head_dropout(y1_embedding)).squeeze(-1),
            self.y2_head(self.head_dropout(y2_embedding)).squeeze(-1),
            self.y3_head(self.head_dropout(y2_embedding)).squeeze(-1),
        ])
        return {
            "logits": logits,
            "embedding_shared": shared_embedding,
            "embedding_y1": y1_embedding,
            "embedding_y2": y2_embedding,
            "chunk_weights": chunk_weights,
            "y1_note_weights": y1_note_weights,
            "y2_note_weights": y2_note_weights,
            "y1_gate": y1_gate,
            "y2_gate": y2_gate,
        }