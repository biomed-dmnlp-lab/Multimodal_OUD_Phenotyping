"""Neural models and training utilities for flat multiclass fusion."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ProjectedConcat(nn.Module):
    def __init__(
        self,
        n_struct: int,
        n_text: int,
        struct_dim: int,
        text_dim: int,
        hidden_dim: int,
        dropout: float,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.struct_projection = nn.Sequential(
            nn.Linear(n_struct, struct_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.text_projection = nn.Sequential(
            nn.Linear(n_text, text_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.classifier = nn.Sequential(
            nn.Linear(struct_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, structured: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        projected_structured = self.struct_projection(structured)
        projected_text = self.text_projection(text)
        fused = torch.cat((projected_structured, projected_text), dim=1)
        return self.classifier(fused)


class GatedFusion(nn.Module):
    def __init__(
        self,
        n_struct: int,
        n_text: int,
        fusion_dim: int,
        hidden_dim: int,
        dropout: float,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.struct_projection = nn.Sequential(
            nn.Linear(n_struct, fusion_dim), nn.ReLU()
        )
        self.text_projection = nn.Sequential(
            nn.Linear(n_text, fusion_dim), nn.ReLU()
        )
        self.gate = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, structured: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        projected_structured = self.struct_projection(structured)
        projected_text = self.text_projection(text)
        gate = self.gate(torch.cat((projected_structured, projected_text), dim=1))
        fused = gate * projected_text + (1.0 - gate) * projected_structured
        return self.classifier(fused)


@dataclass
class FoldPreprocessor:
    imputer: SimpleImputer
    scaler: StandardScaler

    @classmethod
    def fit(cls, structured: np.ndarray) -> "FoldPreprocessor":
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        scaler.fit(imputer.fit_transform(structured))
        return cls(imputer=imputer, scaler=scaler)

    def transform_structured(self, structured: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self.imputer.transform(structured)).astype(np.float32)

    @staticmethod
    def transform_text(text: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(text, axis=1, keepdims=True).clip(min=1e-10)
        return (text / norms).astype(np.float32)


def build_neural_model(
    architecture: str,
    n_struct: int,
    n_text: int,
    params: dict,
    num_classes: int = 4,
) -> nn.Module:
    if architecture == "M3":
        return ProjectedConcat(
            n_struct,
            n_text,
            params["struct_dim"],
            params["text_dim"],
            params["hidden_dim"],
            params["dropout"],
            num_classes,
        )
    if architecture == "M4":
        return GatedFusion(
            n_struct,
            n_text,
            params["fusion_dim"],
            params["hidden_dim"],
            params["dropout"],
            num_classes,
        )
    raise ValueError(f"Unknown neural architecture: {architecture}")


def suggest_neural_params(trial, architecture: str) -> dict:
    params = {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
    }
    if architecture == "M3":
        params.update(
            struct_dim=trial.suggest_categorical("struct_dim", [16, 32, 64]),
            text_dim=trial.suggest_categorical("text_dim", [32, 64, 128]),
        )
    elif architecture == "M4":
        params["fusion_dim"] = trial.suggest_categorical("fusion_dim", [32, 64, 128])
    else:
        raise ValueError(f"Unknown neural architecture: {architecture}")
    return params


def _loader(
    structured: np.ndarray,
    text: np.ndarray,
    target: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(structured),
        torch.from_numpy(text),
        torch.from_numpy(target.astype(np.int64)),
    )
    # persistent_workers requires num_workers > 0; keep off for tiny datasets.
    kwargs = {"pin_memory": pin_memory, "num_workers": num_workers}
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **kwargs)


@torch.no_grad()
def predict_neural(
    model: nn.Module,
    structured: np.ndarray,
    text: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probabilities = []
    loader = _loader(
        structured,
        text,
        np.zeros(len(structured), dtype=np.int64),
        batch_size=256,
        shuffle=False,
    )
    for structured_batch, text_batch, _ in loader:
        logits = model(structured_batch.to(device), text_batch.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def fit_neural(
    architecture: str,
    structured_train: np.ndarray,
    text_train: np.ndarray,
    target_train: np.ndarray,
    params: dict,
    device: torch.device,
    seed: int,
    epochs: int,
    structured_validation: np.ndarray | None = None,
    text_validation: np.ndarray | None = None,
    target_validation: np.ndarray | None = None,
    patience: int = 8,
    metric=None,
    num_classes: int = 4,
) -> tuple[nn.Module, float, int]:
    set_seed(seed)
    model = build_neural_model(
        architecture,
        structured_train.shape[1],
        text_train.shape[1],
        params,
        num_classes=num_classes,
    ).to(device)
    counts = np.bincount(target_train, minlength=num_classes).clip(min=1)
    class_weights = len(target_train) / (num_classes * counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loader = _loader(
        structured_train,
        text_train,
        target_train,
        batch_size=params["batch_size"],
        shuffle=True,
    )
    best_state = None
    best_score = -np.inf
    best_epoch = epochs
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for structured_batch, text_batch, target_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(structured_batch.to(device), text_batch.to(device))
            loss = criterion(logits, target_batch.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if structured_validation is None:
            continue
        probability = predict_neural(
            model, structured_validation, text_validation, device
        )
        score = float(metric(target_validation, probability))
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_score, best_epoch
