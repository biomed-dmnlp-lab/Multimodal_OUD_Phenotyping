"""Train external attention variants on cached task-adapted chunk vectors."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from clinicalbert_hierarchical_attention import ExternalHierarchicalAttentionClassifier
from clinicalbert_multiclass_attention import ExternalMulticlassAttentionClassifier
from oud_utils import MULTICLASS_ORDER


LABEL_KEYS = ("y1", "y2", "y3")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train external attention on task-adapted ClinicalBERT chunks",
    )
    parser.add_argument(
        "--task", choices=["multiclass", "multilabel"], default="multilabel",
    )
    parser.add_argument(
        "--variant",
        choices=["mean_mean", "full_attention"],
        required=True,
    )
    parser.add_argument("--cache-file", type=str, default="")
    parser.add_argument("--output-root", type=str, default="")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--initial-gate", type=float, default=0.05)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--validation-fold", type=int, default=0)
    parser.add_argument("--fold-manifest", type=str, default="")
    parser.add_argument("--outer-fold", type=int, default=-1)
    parser.add_argument("--inner-fold", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-encounters", type=int, default=0)
    parser.add_argument("--loss-weight-y1", type=float, default=1.0)
    parser.add_argument("--loss-weight-y2", type=float, default=1.0)
    parser.add_argument("--loss-weight-y3", type=float, default=1.0)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y_true, probabilities):
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, probabilities))


def safe_ap(y_true, probabilities):
    if len(y_true) == 0 or np.sum(y_true) == 0:
        return np.nan
    return float(average_precision_score(y_true, probabilities))


def masked_bce_loss(logits, labels, masks, head_weights):
    element_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    per_head = (element_loss * masks).sum(dim=0) / masks.sum(dim=0).clamp_min(1.0)
    return torch.sum(per_head * head_weights), per_head.detach()


def prepare_labels(labels_path: Path, task: str):
    labels = (
        pd.read_parquet(labels_path).copy()
        if task == "multiclass"
        else pd.read_csv(labels_path).copy()
    )
    labels["PATENCCSNID"] = labels["CSN"].astype(str)
    if labels["PATENCCSNID"].duplicated().any():
        raise ValueError("Ground truth has duplicate labeled encounter IDs")

    if task == "multiclass":
        required = {"multiclass_label"}
        missing = required.difference(labels.columns)
        if missing:
            raise ValueError(f"Ground truth is missing columns: {sorted(missing)}")
        unknown = set(labels["multiclass_label"]).difference(MULTICLASS_ORDER)
        if unknown:
            raise ValueError(f"Unknown multiclass labels: {sorted(unknown)}")
        class_to_id = {
            label: class_id for class_id, label in enumerate(MULTICLASS_ORDER)
        }
        labels["class_id"] = labels["multiclass_label"].map(class_to_id).astype(int)
        labels["group_id"] = labels["class_id"]
        return labels.set_index("PATENCCSNID")

    labels = labels[labels["GT1_Text_Opioid_Related"].isin(["Yes", "No"])].copy()
    labels["y1"] = labels["GT1_Text_Opioid_Related"].map({"Yes": 1, "No": 0}).astype(int)
    y2_value = labels["GT1_Text_Opioid_Overdose"].map({"Yes": 1, "No": 0})
    labels["y2"] = y2_value.fillna(0).astype(int)
    labels["m2"] = ((labels["y1"] == 1) & y2_value.notna()).astype(int)

    y3_value = labels["GT1_Text_Opioid_Intentionality"].map({
        "Intentional/likely intentional": 1,
        "Unintentional/likely unintentional": 0,
    })
    labels["y3"] = y3_value.fillna(0).astype(int)
    labels["m3"] = (
        (labels["m2"] == 1) & (labels["y2"] == 1) & y3_value.notna()
    ).astype(int)
    labels["m1"] = 1
    labels["group_id"] = np.select(
        [labels["y1"] == 0, labels["y2"] == 0, labels["y3"] == 0],
        [0, 1, 2],
        default=3,
    ).astype(int)
    return labels.set_index("PATENCCSNID")


def build_hierarchy(
    cache_file: Path, labels_path: Path, max_encounters: int, seed: int, task: str,
):
    chunks = pd.read_parquet(cache_file)
    required = {
        "PATID", "PATENCCSNID", "NOTE_ENC_DATE", "NOTE_TYPE2", "note_source_row",
        "note_index", "chunk_index", "chunk_features",
    }
    missing = required.difference(chunks.columns)
    if missing:
        raise ValueError(f"Chunk cache is missing columns: {sorted(missing)}")

    chunks["PATID"] = chunks["PATID"].astype(str)
    chunks["PATENCCSNID"] = chunks["PATENCCSNID"].astype(str)
    chunks = chunks.sort_values(
        ["PATID", "PATENCCSNID", "note_index", "note_source_row", "chunk_index"],
        kind="stable",
    )
    labels = prepare_labels(labels_path, task)

    encounter_rows = []
    for (patid, encounter_id), encounter_group in tqdm(
        chunks.groupby(["PATID", "PATENCCSNID"], sort=False),
        desc="Build encounter hierarchy",
    ):
        if encounter_id not in labels.index:
            continue
        label = labels.loc[encounter_id]
        notes = []
        for note_source_row, note_group in encounter_group.groupby("note_source_row", sort=False):
            embeddings = np.stack(note_group["chunk_features"].to_numpy()).astype(np.float32)
            notes.append({
                "note_source_row": int(note_source_row),
                "note_index": int(note_group["note_index"].iloc[0]),
                "NOTE_ENC_DATE": str(note_group["NOTE_ENC_DATE"].iloc[0]),
                "NOTE_TYPE2": str(note_group["NOTE_TYPE2"].iloc[0]),
                "chunk_indices": note_group["chunk_index"].astype(int).to_numpy(),
                "embeddings": embeddings,
            })
        encounter_row = {
            "PATID": patid,
            "PATENCCSNID": encounter_id,
            "notes": notes,
            "group_id": int(label["group_id"]),
        }
        if task == "multiclass":
            encounter_row.update({
                "class_id": int(label["class_id"]),
                "multiclass_label": str(label["multiclass_label"]),
            })
        else:
            encounter_row.update({
                "y1": int(label["y1"]),
                "y2": int(label["y2"]),
                "y3": int(label["y3"]),
                "m1": int(label["m1"]),
                "m2": int(label["m2"]),
                "m3": int(label["m3"]),
            })
        encounter_rows.append(encounter_row)

    if not encounter_rows:
        raise ValueError("No labeled encounters could be reconstructed from the cache")

    if max_encounters > 0 and max_encounters < len(encounter_rows):
        metadata = pd.DataFrame([
            {key: row[key] for key in ("PATID", "PATENCCSNID", "group_id")}
            for row in encounter_rows
        ])
        pieces = []
        per_group = max(1, max_encounters // 4)
        for group_id in sorted(metadata["group_id"].unique()):
            group = metadata[metadata["group_id"] == group_id]
            pieces.append(group.sample(min(len(group), per_group), random_state=seed))
        selected_ids = set(pd.concat(pieces)["PATENCCSNID"])
        encounter_rows = [row for row in encounter_rows if row["PATENCCSNID"] in selected_ids]
    return encounter_rows


def assign_folds(encounters, n_folds: int, validation_fold: int, seed: int):
    if validation_fold < 0 or validation_fold >= n_folds:
        raise ValueError("validation_fold must be in [0, n_folds)")
    metadata = pd.DataFrame([
        {key: row[key] for key in ("PATID", "PATENCCSNID", "group_id")}
        for row in encounters
    ])
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    metadata["fold"] = -1
    for fold, (_, validation_index) in enumerate(
        splitter.split(metadata, metadata["group_id"], metadata["PATID"])
    ):
        metadata.loc[validation_index, "fold"] = fold
    if (metadata["fold"] < 0).any():
        raise RuntimeError("Some encounters did not receive a fold assignment")

    fold_by_id = dict(zip(metadata["PATENCCSNID"], metadata["fold"]))
    for row in encounters:
        row["fold"] = int(fold_by_id[row["PATENCCSNID"]])
        row["split"] = "validation" if row["fold"] == validation_fold else "train"
    train_indices = [index for index, row in enumerate(encounters) if row["split"] == "train"]
    validation_indices = [index for index, row in enumerate(encounters) if row["split"] == "validation"]
    return train_indices, validation_indices, metadata


def assign_manifest_splits(encounters, manifest_path: Path, outer_fold: int, inner_fold: int):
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

    encounters_by_id = {row["PATENCCSNID"]: row for row in encounters}
    if len(encounters_by_id) != len(encounters):
        raise ValueError("Chunk cache contains duplicate encounter IDs")
    missing_cache = set(manifest["PATENCCSNID"]).difference(encounters_by_id)
    if missing_cache:
        raise ValueError(f"Manifest encounters are missing from the cache: {sorted(missing_cache)[:5]}")

    filtered_encounters = []
    split_rows = []
    for assignment in manifest.itertuples(index=False):
        encounter = encounters_by_id[assignment.PATENCCSNID]
        if str(encounter["PATID"]) != assignment.PATID:
            raise ValueError(f"PATID mismatch for encounter {assignment.PATENCCSNID}")
        assigned_inner_fold = int(getattr(assignment, inner_column))
        if int(assignment.outer_fold) == outer_fold:
            split = "heldout"
        elif assigned_inner_fold == inner_fold:
            split = "inner_validation"
        else:
            split = "train"
        encounter["fold"] = outer_fold
        encounter["split"] = split
        filtered_encounters.append(encounter)
        split_rows.append({
            "PATID": encounter["PATID"],
            "PATENCCSNID": encounter["PATENCCSNID"],
            "outer_fold": outer_fold,
            "assigned_outer_fold": int(assignment.outer_fold),
            "inner_fold": assigned_inner_fold,
            "split": split,
        })

    split_manifest = pd.DataFrame(split_rows)
    if split_manifest.groupby("PATID")["split"].nunique().max() != 1:
        raise ValueError("A patient crosses train, inner-validation, or held-out splits")
    indices = {
        split: split_manifest.index[split_manifest["split"] == split].tolist()
        for split in ("train", "inner_validation", "heldout")
    }
    return (
        filtered_encounters,
        indices["train"],
        indices["inner_validation"],
        indices["heldout"],
        split_manifest,
    )


def encounter_tensors(encounter, device):
    return [torch.from_numpy(note["embeddings"]).to(device) for note in encounter["notes"]]


def evaluate(model, encounters, indices, device, task, head_weights=None, label_keys=()):
    model.eval()
    losses = []
    if task == "multiclass":
        probabilities = []
        targets = []
        with torch.no_grad():
            for index in indices:
                encounter = encounters[index]
                logits = model(encounter_tensors(encounter, device))["logits"]
                target = torch.tensor(
                    [encounter["class_id"]], dtype=torch.long, device=device,
                )
                losses.append(float(F.cross_entropy(logits.unsqueeze(0), target)))
                probabilities.append(torch.softmax(logits, dim=0).cpu().numpy())
                targets.append(encounter["class_id"])
        probability = np.asarray(probabilities)
        target = np.asarray(targets)
        prediction = probability.argmax(axis=1)
        return {
            "loss": float(np.mean(losses)),
            "accuracy": float(accuracy_score(target, prediction)),
            "f1_macro": float(f1_score(
                target, prediction, average="macro", zero_division=0,
            )),
            "macro_ovr_auc": safe_auc_multiclass(target, probability),
            "n": len(target),
        }

    probabilities = {key: [] for key in label_keys}
    targets = {key: [] for key in label_keys}
    masks = {key: [] for key in label_keys}

    with torch.no_grad():
        for index in indices:
            encounter = encounters[index]
            output = model(encounter_tensors(encounter, device))
            logits = output["logits"].unsqueeze(0)
            labels = torch.tensor(
                [[encounter[key] for key in label_keys]], dtype=torch.float32, device=device,
            )
            mask = torch.tensor(
                [[encounter[f"m{head}"] for head in range(1, len(label_keys) + 1)]],
                dtype=torch.float32,
                device=device,
            )
            loss, _ = masked_bce_loss(logits, labels, mask, head_weights)
            losses.append(float(loss))
            prob = torch.sigmoid(logits[0]).cpu().numpy()
            for head, key in enumerate(label_keys):
                probabilities[key].append(float(prob[head]))
                targets[key].append(encounter[key])
                masks[key].append(encounter[f"m{head + 1}"])

    metrics = {"loss": float(np.mean(losses))}
    for key in label_keys:
        target = np.asarray(targets[key])
        probability = np.asarray(probabilities[key])
        valid = np.asarray(masks[key], dtype=bool)
        metrics[f"{key}_auc"] = safe_auc(target[valid], probability[valid])
        metrics[f"{key}_ap"] = safe_ap(target[valid], probability[valid])
        metrics[f"{key}_n"] = int(valid.sum())
        metrics[f"{key}_pos"] = int(target[valid].sum())
    selection_values = [metrics[f"{key}_auc"] for key in label_keys[:2]]
    metrics["selection_auc"] = float(np.nanmean(selection_values))
    return metrics


def safe_auc_multiclass(target, probability):
    # Macro OVR AUROC averaged over the classes actually present in `target`;
    # rare classes may be absent from a small inner-CV validation split.
    target = np.asarray(target)
    present = np.unique(target)
    if len(target) == 0 or len(present) < 2:
        return np.nan
    aucs = []
    for cls in present:
        binary = (target == cls).astype(int)
        if 0 < binary.sum() < len(binary):
            aucs.append(roc_auc_score(binary, probability[:, cls]))
    if not aucs:
        return np.nan
    return float(np.mean(aucs))


def train_model(
    model, encounters, train_indices, validation_indices, device, args, task, label_keys,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    head_weights = None
    if task == "multilabel":
        head_weights = torch.tensor(
            [args.loss_weight_y1, args.loss_weight_y2, args.loss_weight_y3][:len(label_keys)],
            dtype=torch.float32,
            device=device,
        )
    history = []
    best_score = -np.inf
    best_state = None
    epochs_without_improvement = 0
    rng = np.random.default_rng(args.random_state)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_indices)
        batch_losses = []
        for start in tqdm(
            range(0, len(order), args.batch_size),
            desc=f"{args.variant} epoch {epoch}/{args.epochs}",
        ):
            batch_indices = order[start : start + args.batch_size]
            logits = []
            labels = []
            masks = []
            for index in batch_indices:
                encounter = encounters[int(index)]
                output = model(encounter_tensors(encounter, device))
                logits.append(output["logits"])
                if task == "multiclass":
                    labels.append(encounter["class_id"])
                else:
                    labels.append([encounter[key] for key in label_keys])
                    masks.append([
                        encounter[f"m{head}"] for head in range(1, len(label_keys) + 1)
                    ])
            logits_tensor = torch.stack(logits)
            if task == "multiclass":
                labels_tensor = torch.tensor(labels, dtype=torch.long, device=device)
                loss = F.cross_entropy(logits_tensor, labels_tensor)
            else:
                labels_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
                masks_tensor = torch.tensor(masks, dtype=torch.float32, device=device)
                loss, _ = masked_bce_loss(
                    logits_tensor, labels_tensor, masks_tensor, head_weights,
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))

        validation = evaluate(
            model, encounters, validation_indices, device, task, head_weights, label_keys,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            **{f"validation_{key}": value for key, value in validation.items()},
        }
        history.append(row)
        score = (
            validation["macro_ovr_auc"]
            if task == "multiclass" else validation["selection_auc"]
        )
        detail = (
            f"macro_auc={score:.4f} f1_macro={validation['f1_macro']:.4f}"
            if task == "multiclass"
            else " ".join(
                f"{key}={validation[f'{key}_auc']:.4f}" for key in label_keys
            )
        )
        print(
            f"Epoch {epoch:02d} | train_loss={row['train_loss']:.4f} "
            f"| val_{detail} select={score:.4f}"
        )
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch} epochs")
                break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was selected")
    model.load_state_dict(best_state)
    return history, float(best_score), head_weights


def export_artifacts(model, encounters, device, output_dir: Path, variant: str, task: str):
    model.eval()
    embedding_rows = []
    chunk_weight_rows = []
    note_weight_rows = []

    with torch.no_grad():
        for encounter in tqdm(encounters, desc=f"Export {variant}"):
            output = model(encounter_tensors(encounter, device))
            probabilities = (
                torch.softmax(output["logits"], dim=0).cpu().numpy()
                if task == "multiclass"
                else torch.sigmoid(output["logits"]).cpu().numpy()
            )
            embedding_row = {
                "PATID": encounter["PATID"],
                "PATENCCSNID": encounter["PATENCCSNID"],
                "fold": encounter["fold"],
                "split": encounter["split"],
                "num_notes": len(encounter["notes"]),
                "total_chunks": sum(len(note["chunk_indices"]) for note in encounter["notes"]),
                "embedding_shared": output["embedding_shared"].cpu().numpy().tolist(),
            }
            if task == "multiclass":
                embedding_row["embedding_multiclass"] = (
                    output["embedding_multiclass"].cpu().numpy().tolist()
                )
                embedding_row.update({
                    f"prob_{label}": float(probabilities[class_id])
                    for class_id, label in enumerate(MULTICLASS_ORDER)
                })
            else:
                embedding_row.update({
                    "prob_y1": float(probabilities[0]),
                    "prob_y2_conditional": float(probabilities[1]),
                    "prob_y3_conditional": float(probabilities[2]),
                    "embedding_y1": output["embedding_y1"].cpu().numpy().tolist(),
                    "embedding_y2": output["embedding_y2"].cpu().numpy().tolist(),
                })
            embedding_rows.append(embedding_row)
            primary_note_weights = output[
                "multiclass_note_weights" if task == "multiclass" else "y1_note_weights"
            ].cpu().numpy()
            y2_note_weights = (
                output["y2_note_weights"].cpu().numpy() if task == "multilabel" else None
            )
            for note_position, note in enumerate(encounter["notes"]):
                note_weight_row = {
                    "PATID": encounter["PATID"],
                    "PATENCCSNID": encounter["PATENCCSNID"],
                    "note_source_row": note["note_source_row"],
                    "note_index": note["note_index"],
                    "NOTE_ENC_DATE": note["NOTE_ENC_DATE"],
                    "NOTE_TYPE2": note["NOTE_TYPE2"],
                    (
                        "multiclass_note_attention_weight"
                        if task == "multiclass" else "y1_note_attention_weight"
                    ): float(primary_note_weights[note_position]),
                }
                if y2_note_weights is not None:
                    note_weight_row["y2_note_attention_weight"] = float(
                        y2_note_weights[note_position]
                    )
                note_weight_rows.append(note_weight_row)
                chunk_weights = output["chunk_weights"][note_position].cpu().numpy()
                for chunk_position, chunk_index in enumerate(note["chunk_indices"]):
                    chunk_weight_rows.append({
                        "PATID": encounter["PATID"],
                        "PATENCCSNID": encounter["PATENCCSNID"],
                        "note_source_row": note["note_source_row"],
                        "note_index": note["note_index"],
                        "chunk_index": int(chunk_index),
                        "chunk_attention_weight": float(chunk_weights[chunk_position]),
                    })

    embedding_file = output_dir / f"encounter_embeddings_{variant}.parquet"
    chunk_weight_file = output_dir / f"chunk_attention_weights_{variant}.parquet"
    note_weight_file = output_dir / f"note_attention_weights_{variant}.parquet"
    pd.DataFrame(embedding_rows).to_parquet(embedding_file, index=False, engine="pyarrow")
    pd.DataFrame(chunk_weight_rows).to_parquet(chunk_weight_file, index=False, engine="pyarrow")
    pd.DataFrame(note_weight_rows).to_parquet(note_weight_file, index=False, engine="pyarrow")
    return embedding_file, chunk_weight_file, note_weight_file


def main():
    args = parse_args()
    set_seed(args.random_state)
    if args.fold_manifest and args.outer_fold < 0:
        raise ValueError("--fold-manifest requires --outer-fold")
    if args.outer_fold >= 5:
        raise ValueError("--outer-fold must be in [0, 5)")
    task_family = (
        "clinicalbert_task_adapted_multiclass"
        if args.task == "multiclass" else "clinicalbert_task_adapted_multilabel"
    )
    default_cache = (
        PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
        / task_family / "development_global" / "chunk"
        / "clinical_notes_chunk_embeddings.parquet"
    )
    default_output_root = (
        PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
        / task_family / "development_global"
    )
    default_manifest = (
        PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
        / "clinicalbert_task_adapted_multilabel" / "outer_cv" / "fold_manifest.csv"
    )
    if args.outer_fold >= 0:
        default_output_root = (
            PROJECT_ROOT / "data" / "processed" / "feature" / "note_embedding"
            / task_family / "outer_cv" / f"fold_{args.outer_fold}"
        )
        default_cache = default_output_root / "chunk" / "clinical_notes_chunk_embeddings.parquet"
    cache_file = Path(args.cache_file).expanduser().resolve() if args.cache_file else default_cache
    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else default_output_root
    output_dir = output_root / args.variant
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = (
        PROJECT_ROOT / "data" / "processed" / "ground truth"
        / (
            "ground_truth_labels.parquet"
            if args.task == "multiclass" else "HEAL_ground_truth.csv"
        )
    )

    encounters = build_hierarchy(
        cache_file, labels_path, args.max_encounters, args.random_state, args.task,
    )
    heldout_indices = []
    if args.outer_fold >= 0:
        manifest_path = (
            Path(args.fold_manifest).expanduser().resolve()
            if args.fold_manifest else default_manifest
        )
        (
            encounters,
            train_indices,
            validation_indices,
            heldout_indices,
            fold_manifest,
        ) = assign_manifest_splits(
            encounters, manifest_path, args.outer_fold, args.inner_fold,
        )
    else:
        manifest_path = None
        train_indices, validation_indices, fold_manifest = assign_folds(
            encounters, args.n_folds, args.validation_fold, args.random_state,
        )
    embedding_dim = int(encounters[0]["notes"][0]["embeddings"].shape[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_class = (
        ExternalMulticlassAttentionClassifier
        if args.task == "multiclass" else ExternalHierarchicalAttentionClassifier
    )
    label_keys = () if args.task == "multiclass" else LABEL_KEYS
    model = model_class(
        embedding_dim=embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        variant=args.variant,
        initial_gate=args.initial_gate,
    ).to(device)

    print(f"Variant: {args.variant}")
    print(f"Task: {args.task}")
    print(f"Cache: {cache_file}")
    print(f"Encounters: {len(encounters)} (train={len(train_indices)}, validation={len(validation_indices)})")
    if heldout_indices:
        print(f"Held-out encounters: {len(heldout_indices)}")
    print(f"Device: {device}")
    fold_file = output_dir / "fold_manifest.csv"
    fold_manifest.to_csv(fold_file, index=False)
    if args.dry_run:
        print("Dry run complete: split contract validated; model training skipped.")
        return
    if args.variant == "mean_mean":
        history = []
        best_score = None
        validation_metrics = {}
    else:
        history, best_score, head_weights = train_model(
            model, encounters, train_indices, validation_indices, device, args,
            args.task, label_keys,
        )
        validation_metrics = evaluate(
            model, encounters, validation_indices, device, args.task,
            head_weights, label_keys,
        )

    checkpoint_file = output_dir / f"model_{args.variant}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "embedding_dim": embedding_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "variant": args.variant,
            "initial_gate": args.initial_gate,
            "class_order": list(MULTICLASS_ORDER) if args.task == "multiclass" else None,
        },
        "best_selection_auc": best_score,
        "validation_metrics": validation_metrics,
        "train_encounter_ids": [encounters[index]["PATENCCSNID"] for index in train_indices],
        "validation_encounter_ids": [
            encounters[index]["PATENCCSNID"] for index in validation_indices
        ],
        "heldout_encounter_ids": [
            encounters[index]["PATENCCSNID"] for index in heldout_indices
        ],
        "args": vars(args),
    }, checkpoint_file)
    history_file = output_dir / "training_history.csv"
    pd.DataFrame(history).to_csv(history_file, index=False)
    embedding_file, chunk_weight_file, note_weight_file = export_artifacts(
        model, encounters, device, output_dir, args.variant, args.task,
    )

    summary = {
        "variant": args.variant,
        "task": args.task,
        "evaluation_scope": "outer_cv" if args.outer_fold >= 0 else "development_global",
        "outer_fold": args.outer_fold if args.outer_fold >= 0 else None,
        "inner_fold": args.inner_fold if args.outer_fold >= 0 else None,
        "source_fold_manifest": str(manifest_path) if manifest_path is not None else None,
        "selection_metric": (
            "macro one-vs-rest validation AUROC"
            if args.task == "multiclass"
            else "mean validation AUROC of Y1 and conditional Y2; Y3 excluded from selection"
        ),
        "n_encounters": len(encounters),
        "n_train": len(train_indices),
        "n_validation": len(validation_indices),
        "n_heldout": len(heldout_indices),
        "best_selection_auc": best_score,
        "validation_metrics": validation_metrics,
        "learned_gates": {
            "multiclass": float(torch.sigmoid(
                model.multiclass_residual.gate_logit
            ).detach().cpu())
            if getattr(model, "multiclass_residual", None) is not None else 0.0,
            "y1": float(torch.sigmoid(model.y1_residual.gate_logit).detach().cpu())
            if getattr(model, "y1_residual", None) is not None else 0.0,
            "y2": float(torch.sigmoid(model.y2_residual.gate_logit).detach().cpu())
            if getattr(model, "y2_residual", None) is not None else 0.0,
        },
        "output_files": {
            "checkpoint": str(checkpoint_file),
            "history": str(history_file),
            "fold_manifest": str(fold_file),
            "embeddings": str(embedding_file),
            "chunk_attention_weights": str(chunk_weight_file),
            "note_attention_weights": str(note_weight_file),
        },
        "args": vars(args),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()