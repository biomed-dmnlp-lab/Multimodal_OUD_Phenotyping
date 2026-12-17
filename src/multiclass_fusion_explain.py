"""Hierarchical (Owen) SHAP for the flat four-class M4 gated-fusion model.

Coalition structure: {structured: EHR features, notes: ClinicalBERT chunks}.

Level 1  exact two-player Shapley over {structured, notes}.
Level 2  Owen values for structured features and for note chunks. Each group sums
         exactly to its level-1 modality value.
Level 3  sentence-segment occlusion inside the top chunks (re-encoded with the
         fold-specific task-adapted ClinicalBERT) for phrase-level evidence.

Absent players are replaced interventionally by outer-train background rows, and
every value is on the final M4 class-probability scale. M4 is refit per outer fold
from the saved 05 hyperparameters and checked against the 05 OOF predictions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from clinicalbert_multiclass_attention import ExternalMulticlassAttentionClassifier
from multiclass_multimodal_experiment import load_experiment_data, macro_ovr_auroc
from multiclass_multimodal_fusion import FoldPreprocessor, fit_neural, predict_neural
from oud_utils import FROZEN_FOLDS_SHA256, MULTICLASS_ORDER, align_outer_folds


# Must match the structured blocks used by the 05 fusion run (2026-09-30 rerun: all 74, incl. Block 5).
EXCLUDED_BLOCKS = ()
PROBABILITY_COLUMNS = [f"prob_{label}" for label in MULTICLASS_ORDER]

CONCEPT_LEXICON = {
    "Naloxone / Narcan": r"\bnaloxone\b|\bnarcan\b",
    "Overdose": r"\boverdos\w*",
    "Unresponsive / found down": r"\bunresponsive\b|\bfound down\b|\bobtunded\b|\bunarousable\b",
    "Resp. depression / pinpoint pupils": r"respiratory depression|\bpinpoint\b|\bmiosis\b|\bapneic\b",
    "Heroin": r"\bheroin\b",
    "Fentanyl": r"\bfentanyl\b",
    "Prescription opioids": (
        r"\boxycodone\b|\bpercocet\b|\boxycontin\b|\bhydrocodone\b|\bvicodin\b"
        r"|\bmorphine\b|\bdilaudid\b|\bhydromorphone\b|\btramadol\b"
    ),
    "Opioid / opiate (general)": r"\bopioid\w*|\bopiate\w*",
    "Opioid use disorder": r"\bOUD\b|opioid use disorder|opioid dependence|opioid abuse",
    "MOUD": (
        r"\bbuprenorphine\b|\bsuboxone\b|\bsubutex\b|\bmethadone\b|\bvivitrol\b|\bnaltrexone\b"
    ),
    "Injection drug use": r"\bIVDU\b|\bIVDA\b|\bPWID\b|\binject\w* drug|\bIV drug",
    "Withdrawal": r"\bwithdrawal\b|\bCOWS\b",
    "Suicidality": r"\bsuicid\w*",
    "Intentional / self-harm": r"(?<!un)intentional\w*|\bself[- ]harm\w*|\bingestion\b",
    "Denies drug use": r"\bdenies\b[^.]{0,40}\b(?:drug|opioid|heroin|substance|illicit)",
    "Substance use (general)": r"\bsubstance (?:use|abuse)\b|\bpolysubstance\b|\bdrug (?:use|abuse)\b",
    "Alcohol": r"\balcohol\w*|\bETOH\b",
    "Benzodiazepines": (
        r"\bbenzo\w*|\bxanax\b|\balprazolam\b|\bklonopin\b|\bclonazepam\b|\bativan\b|\blorazepam\b"
    ),
    "Cocaine / stimulants": r"\bcocaine\b|\bcrack\b|\bmethamphetamine\b|\bamphetamine\w*",
    "Urine drug screen": r"\bUDS\b|urine (?:drug|tox)\w*|\btox(?:icology)? screen",
    "Chronic pain": r"chronic pain|\bpain management\b",
    "Depression / psychiatric": r"\bdepress\w*|\bbipolar\b|\bschizo\w*|\bpsychiatr\w*",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hierarchical SHAP for the flat multiclass M4 gated-fusion model",
    )
    parser.add_argument("--embedding-variant", default="full_attention")
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--n-perm-structured", type=int, default=32)
    parser.add_argument("--n-perm-text", type=int, default=128)
    parser.add_argument("--n-top-chunks", type=int, default=3)
    parser.add_argument("--max-segment-words", type=int, default=30)
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-segments", action="store_true")
    parser.add_argument("--fusion-results-dir", default="")
    parser.add_argument("--results-dir", default="")
    return parser.parse_args()


# ── M4 decomposition ─────────────────────────────────────────────────────────

def fused_probability(model, projected_structured, projected_text):
    projected_structured, projected_text = torch.broadcast_tensors(
        projected_structured, projected_text,
    )
    gate = model.gate(torch.cat((projected_structured, projected_text), dim=-1))
    fused = gate * projected_text + (1.0 - gate) * projected_structured
    return torch.softmax(model.classifier(fused), dim=-1)


def l2_normalize(embedding):
    return embedding / embedding.norm(dim=-1, keepdim=True).clamp_min(1e-10)


# ── Permutation-sampled Shapley along coalition paths ────────────────────────

def antithetic_permutations(n_players, n_permutations, rng):
    half = max(1, n_permutations // 2)
    forward = [rng.permutation(n_players) for _ in range(half)]
    return np.asarray(forward + [order[::-1] for order in forward])


def coalition_masks(permutations):
    """M x (n+1) x n bool: step t contains the first t players of each permutation."""
    n_perm, n_players = permutations.shape
    rank = torch.empty_like(permutations)
    rank.scatter_(
        1, permutations,
        torch.arange(n_players, device=permutations.device).expand(n_perm, n_players),
    )
    steps = torch.arange(n_players + 1, device=permutations.device)
    return rank[:, None, :] < steps[None, :, None]


def path_contributions(values, permutations):
    """values M x (n+1) x C along each permutation path -> M x n x C per player."""
    marginal = values[:, 1:] - values[:, :-1]
    per_player = torch.empty_like(marginal)
    per_player.scatter_(1, permutations[..., None].expand_as(marginal), marginal)
    return per_player


def summarize_permutations(per_player):
    half = per_player.shape[0] // 2
    mean = per_player.mean(0)
    if half < 2:
        return mean, torch.full_like(mean, float("nan"))
    pairs = 0.5 * (per_player[:half] + per_player[half: 2 * half])
    return mean, pairs.std(0) / math.sqrt(half)


# ── Level 1: exact modality Shapley ──────────────────────────────────────────

@torch.no_grad()
def modality_shapley(model, xs, xt, background_structured, background_text):
    ps_x, pt_x = model.struct_projection(xs), model.text_projection(xt)
    ps_b = model.struct_projection(background_structured)
    pt_b = model.text_projection(background_text)
    f_full = fused_probability(model, ps_x, pt_x)
    f_structured = fused_probability(model, ps_x[:, None], pt_b[None]).mean(1)
    f_notes = fused_probability(model, ps_b[None], pt_x[:, None]).mean(1)
    f_empty = fused_probability(model, ps_b, pt_b).mean(0).expand_as(f_full)
    gate = model.gate(torch.cat((ps_x, pt_x), dim=-1))
    text_mass = (gate * pt_x).abs().sum(1)
    structured_mass = ((1.0 - gate) * ps_x).abs().sum(1)
    return {
        "f_empty": f_empty,
        "f_structured": f_structured,
        "f_notes": f_notes,
        "f_full": f_full,
        "phi_structured": 0.5 * (f_structured - f_empty) + 0.5 * (f_full - f_notes),
        "phi_notes": 0.5 * (f_notes - f_empty) + 0.5 * (f_full - f_structured),
        "alpha_notes": gate.mean(1),
        "notes_magnitude_share": text_mass / (text_mass + structured_mass).clamp_min(1e-12),
    }


# ── Level 2a: structured-feature Owen values ────────────────────────────────

@torch.no_grad()
def structured_owen(model, xs, pt_x, background_structured, pt_b, permutations, perm_batch=4):
    """Owen value = 1/2 Shapley(notes present) + 1/2 Shapley(notes absent)."""
    masks = coalition_masks(permutations).float()
    present, absent = [], []
    for start in range(0, len(permutations), perm_batch):
        mask = masks[start: start + perm_batch, :, None, :]
        ps = model.struct_projection(mask * xs + (1.0 - mask) * background_structured)
        present.append(fused_probability(model, ps, pt_x).mean(2))
        absent.append(fused_probability(model, ps, pt_b).mean(2))
    per_present = path_contributions(torch.cat(present), permutations)
    per_absent = path_contributions(torch.cat(absent), permutations)
    owen, se = summarize_permutations(0.5 * (per_present + per_absent))
    return owen, per_present.mean(0), per_absent.mean(0), se


# ── Level 2b: note-chunk Owen values ─────────────────────────────────────────

def load_attention_pooler(path: Path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = {k: v for k, v in checkpoint["config"].items() if k != "class_order"}
    model = ExternalMulticlassAttentionClassifier(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if model.variant != "full_attention":
        raise ValueError(f"Expected full_attention pooler, got {model.variant}")
    return model.eval()


def pool_encounter(pooler, chunks, note_position, n_notes, mask):
    """Vectorised full_attention pooling for R coalitions of one encounter's chunks.

    chunks: m x d (shared) or R x m x d; mask: R x m bool. Mirrors
    ExternalMulticlassAttentionClassifier.forward on the retained chunks.
    """
    onehot = F.one_hot(note_position, n_notes).to(torch.float32)
    scores = pooler.chunk_attention.scorer(chunks).squeeze(-1).expand(mask.shape)
    masked = scores.masked_fill(~mask, float("-inf"))
    note_max = torch.where(
        onehot.bool()[None], masked[:, :, None], torch.tensor(float("-inf"), device=mask.device),
    ).amax(1)
    note_present = torch.isfinite(note_max)
    shift = torch.where(mask, note_max[:, note_position], torch.zeros_like(scores))
    weight = torch.where(mask, torch.exp(scores - shift), torch.zeros_like(scores))
    weight = weight / (weight @ onehot)[:, note_position].clamp_min(1e-30)
    note_weights = weight[:, :, None] * onehot[None]
    equation = "rmj,md->rjd" if chunks.dim() == 2 else "rmj,rmd->rjd"
    notes = torch.einsum(equation, note_weights, chunks)
    shared = (notes * note_present[..., None]).sum(1) / note_present.sum(1, keepdim=True)
    note_scores = pooler.note_key(notes) @ pooler.multiclass_query / math.sqrt(pooler.hidden_dim)
    note_attention = torch.softmax(note_scores.masked_fill(~note_present, float("-inf")), dim=1)
    attended = (note_attention[..., None] * notes).sum(1)
    gate = torch.sigmoid(pooler.multiclass_residual.gate_logit)
    return (1.0 - gate) * shared + gate * attended, weight, note_attention


@torch.no_grad()
def text_owen(
    model, pooler, chunks, note_position, n_notes, ps_x, ps_b,
    f_structured, f_empty, permutations, row_batch=256,
):
    """Owen value per chunk; empty coalition = background note embedding."""
    n_perm, n_chunks = permutations.shape
    masks = coalition_masks(permutations)[:, 1:].reshape(-1, n_chunks)
    present, absent = [], []
    for start in range(0, len(masks), row_batch):
        embedding, _, _ = pool_encounter(
            pooler, chunks, note_position, n_notes, masks[start: start + row_batch],
        )
        pt = model.text_projection(l2_normalize(embedding))
        present.append(fused_probability(model, ps_x, pt))
        absent.append(fused_probability(model, ps_b[None], pt[:, None]).mean(1))
    n_classes = f_empty.shape[-1]
    present = torch.cat((
        f_structured.expand(n_perm, 1, n_classes),
        torch.cat(present).reshape(n_perm, n_chunks, n_classes),
    ), dim=1)
    absent = torch.cat((
        f_empty.expand(n_perm, 1, n_classes),
        torch.cat(absent).reshape(n_perm, n_chunks, n_classes),
    ), dim=1)
    per_present = path_contributions(present, permutations)
    per_absent = path_contributions(absent, permutations)
    owen, se = summarize_permutations(0.5 * (per_present + per_absent))
    return owen, per_present.mean(0), per_absent.mean(0), se


# ── Level 3: segment occlusion inside top chunks ────────────────────────────

def split_segments(text: str, max_words: int):
    parts = re.split(r"(?<=[.!?;])\s+|\s+•\s+|\s+\[\]\s+", text)
    segments = []
    for part in parts:
        words = part.split()
        for start in range(0, len(words), max_words):
            segments.append(" ".join(words[start: start + max_words]))
    return [segment for segment in segments if segment]


def load_chunk_text_fn(project_root: Path):
    path = (
        project_root / "scripts" / "models" / "note_clinicalbert_finetune"
        / "05_cache_task_adapted_chunks.py"
    )
    spec = importlib.util.spec_from_file_location("cache_task_adapted_chunks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.chunk_text


@torch.no_grad()
def encode_texts(texts, tokenizer, encoder, device, batch_size):
    order = np.argsort([len(text) for text in texts])
    output = np.zeros((len(texts), encoder.config.hidden_size), dtype=np.float32)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    )
    for start in tqdm(range(0, len(texts), batch_size), desc="Encode segments", leave=False):
        index = order[start: start + batch_size]
        inputs = tokenizer(
            [texts[i] for i in index], return_tensors="pt", truncation=True,
            padding=True, max_length=512,
        )
        inputs.pop("token_type_ids", None)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with autocast:
            hidden = encoder(**inputs).last_hidden_state[:, 0, :]
        output[index] = hidden.float().cpu().numpy()
    return output


# ── Driver ───────────────────────────────────────────────────────────────────

def _long_by_class(frame: pd.DataFrame, arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    """Repeat unit-level rows for each class and attach N x C arrays as columns."""
    n_classes = len(MULTICLASS_ORDER)
    out = frame.loc[frame.index.repeat(n_classes)].reset_index(drop=True)
    out.insert(len(frame.columns), "class", np.tile(MULTICLASS_ORDER, len(frame)))
    for name, values in arrays.items():
        out[name] = np.asarray(values).reshape(-1)
    return out


def run(project_root: Path):
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fusion_dir = (
        Path(args.fusion_results_dir).expanduser().resolve() if args.fusion_results_dir
        else project_root / "results" / "05_multiclass_multimodal_fusion"
    )
    results_dir = (
        Path(args.results_dir).expanduser().resolve() if args.results_dir
        else project_root / "results" / "07_multiclass_gated_fusion_interpretability"
    )
    model_dir = project_root / "models" / "trained" / "m4_gated_fusion"
    model_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "phi_text").mkdir(parents=True, exist_ok=True)

    fusion_summary = json.loads((fusion_dir / "run_summary.json").read_text())
    if fusion_summary["embedding_variant"] != args.embedding_variant:
        raise ValueError("Embedding variant differs from the 05 fusion run")
    hyper = pd.read_csv(fusion_dir / "best_hyperparameters.csv")
    hyper = hyper[hyper["model"] == "M4"].set_index("outer_fold")
    oof = pd.read_csv(fusion_dir / "oof_predictions.csv", dtype={"PATID": str, "PATENCCSNID": str})
    oof = oof[oof["model"] == "M4"].set_index("PATENCCSNID")

    cohort, structured_all, fold_text = load_experiment_data(
        project_root, args.embedding_variant, 5,
    )
    feature_dir = project_root / "data" / "processed" / "feature" / "structured"
    all_columns = [
        c for c in pd.read_parquet(feature_dir / "X_structured_encounter_analysis.parquet").columns
        if c != "PATENCCSNID"
    ]
    dictionary = pd.read_csv(feature_dir / "feature_dictionary.csv").set_index("feature_name")
    feature_names = [c for c in all_columns if dictionary.loc[c, "block"] not in EXCLUDED_BLOCKS]
    feature_blocks = dictionary.loc[feature_names, "block"].tolist()
    structured = structured_all[:, [all_columns.index(c) for c in feature_names]]
    target = cohort["class_id"].to_numpy()
    encounter_ids = cohort["PATENCCSNID"].to_numpy()
    fold_ids = align_outer_folds(cohort["PATENCCSNID"], project_root=project_root)
    print(f"Cohort {len(cohort)} | structured features {len(feature_names)} | device {device}")

    chunk_text_fn = load_chunk_text_fn(project_root)
    notes_text = pd.read_csv(
        project_root / "data" / "processed" / "clean" / "notes_cleaned.csv",
        usecols=["PATENCCSNID", "NOTE_FULL_TEXT_CLEAN"], dtype={"PATENCCSNID": str},
    )
    outer_root = (
        project_root / "data" / "processed" / "feature" / "note_embedding"
        / "clinicalbert_task_adapted_multiclass" / "outer_cv"
    )
    rng = np.random.default_rng(args.random_state)

    encounter_rows, structured_rows, chunk_rows, segment_rows = [], [], [], []
    reproduction_rows, efficiency_rows = [], []
    arrays = {key: [] for key in (
        "f_empty", "f_structured", "f_notes", "f_full", "phi_structured", "phi_notes",
    )}
    struct_arrays = {key: [] for key in ("phi_owen", "phi_notes_present", "phi_notes_absent", "se")}
    chunk_arrays = {key: [] for key in ("phi_owen", "phi_structured_present", "phi_structured_absent", "se")}

    for fold in args.folds:
        train_idx = np.where(fold_ids != fold)[0]
        test_idx = np.where(fold_ids == fold)[0]
        params = json.loads(hyper.loc[fold, "params_json"])
        epochs = int(hyper.loc[fold, "selected_epochs"])
        seed = args.random_state + fold

        processor = FoldPreprocessor.fit(structured[train_idx])
        xs_np = processor.transform_structured(structured)
        xt_np = processor.transform_text(fold_text[fold])
        model, _, _ = fit_neural(
            "M4", xs_np[train_idx], xt_np[train_idx], target[train_idx], params,
            device, seed, epochs, num_classes=len(MULTICLASS_ORDER),
        )
        model.eval()
        torch.save({
            "model_state_dict": model.state_dict(),
            "params": params, "selected_epochs": epochs, "seed": seed,
            "feature_names": feature_names,
            "imputer_statistics": processor.imputer.statistics_,
            "scaler_mean": processor.scaler.mean_, "scaler_scale": processor.scaler.scale_,
        }, model_dir / f"m4_fold_{fold}.pt")

        refit = predict_neural(model, xs_np[test_idx], xt_np[test_idx], device)
        original = oof.loc[encounter_ids[test_idx], PROBABILITY_COLUMNS].to_numpy()
        reproduction_rows.append({
            "outer_fold": fold, "n": len(test_idx), "epochs": epochs, "seed": seed,
            "max_abs_prob_diff": float(np.abs(refit - original).max()),
            "mean_abs_prob_diff": float(np.abs(refit - original).mean()),
            "argmax_agreement": float((refit.argmax(1) == original.argmax(1)).mean()),
            "auroc_refit": macro_ovr_auroc(target[test_idx], refit),
            "auroc_05_oof": macro_ovr_auroc(target[test_idx], original),
        })
        print(reproduction_rows[-1])

        xs = torch.from_numpy(xs_np).to(device)
        xt = torch.from_numpy(xt_np).to(device)
        bs, bt = xs[train_idx], xt[train_idx]
        level1 = modality_shapley(model, xs[test_idx], xt[test_idx], bs, bt)
        with torch.no_grad():
            ps_b, pt_b = model.struct_projection(bs), model.text_projection(bt)
            ps_x_all = model.struct_projection(xs[test_idx])
            pt_x_all = model.text_projection(xt[test_idx])
        predicted = level1["f_full"].argmax(1).cpu().numpy()
        for key in arrays:
            arrays[key].append(level1[key].cpu().numpy())
        for local, position in enumerate(test_idx):
            encounter_rows.append({
                "PATID": cohort.iloc[position]["PATID"],
                "PATENCCSNID": encounter_ids[position],
                "outer_fold": fold,
                "true_class": MULTICLASS_ORDER[target[position]],
                "predicted_class": MULTICLASS_ORDER[predicted[local]],
                "alpha_notes": float(level1["alpha_notes"][local]),
                "alpha_structured": float(1.0 - level1["alpha_notes"][local]),
                "notes_magnitude_share": float(level1["notes_magnitude_share"][local]),
                **{f"refit_{c}": float(refit[local, k]) for k, c in enumerate(PROBABILITY_COLUMNS)},
            })

        # Level 2a
        struct_sum = np.zeros((len(test_idx), len(MULTICLASS_ORDER)))
        for local, position in enumerate(tqdm(test_idx, desc=f"fold {fold} structured Owen")):
            struct_perms = torch.from_numpy(
                antithetic_permutations(len(feature_names), args.n_perm_structured, rng),
            ).to(device)
            owen, present, absent, se = structured_owen(
                model, xs[position], pt_x_all[local], bs, pt_b, struct_perms,
            )
            struct_sum[local] = owen.sum(0).cpu().numpy()
            structured_rows.append(pd.DataFrame({
                "PATENCCSNID": encounter_ids[position], "outer_fold": fold,
                "feature": feature_names, "block": feature_blocks,
                "feature_value": structured[position],
            }))
            for key, value in zip(struct_arrays, (owen, present, absent, se)):
                struct_arrays[key].append(value.cpu().numpy())

        # Level 2b
        pooler = load_attention_pooler(
            outer_root / f"fold_{fold}" / args.embedding_variant
            / f"model_{args.embedding_variant}.pt", device,
        )
        cache_dir = outer_root / f"fold_{fold}" / "chunk"
        cache_args = json.loads((cache_dir / "cache_metadata.json").read_text())["args"]
        chunks = pd.read_parquet(
            cache_dir / "clinical_notes_chunk_embeddings.parquet",
            filters=[("split", "==", "heldout")],
        )
        chunks["PATENCCSNID"] = chunks["PATENCCSNID"].astype(str)
        chunks = chunks.sort_values(
            ["PATENCCSNID", "note_index", "note_source_row", "chunk_index"], kind="stable",
        )
        chunk_groups = dict(tuple(chunks.groupby("PATENCCSNID", sort=False)))
        stored = pd.read_parquet(
            outer_root / f"fold_{fold}" / args.embedding_variant
            / f"encounter_embeddings_{args.embedding_variant}.parquet",
            columns=["PATENCCSNID", "embedding_multiclass"],
        )
        stored = stored.assign(PATENCCSNID=stored["PATENCCSNID"].astype(str)).set_index("PATENCCSNID")

        encoder = tokenizer = None
        if not args.skip_segments:
            encoder_dir = outer_root / f"fold_{fold}" / "stage1" / "task_adapted_encoder"
            tokenizer = AutoTokenizer.from_pretrained(str(encoder_dir), local_files_only=True)
            encoder = AutoModel.from_pretrained(str(encoder_dir), local_files_only=True).to(device).eval()

        segment_jobs = []
        for local, position in enumerate(tqdm(test_idx, desc=f"fold {fold} chunk Owen")):
            encounter_id = encounter_ids[position]
            group = chunk_groups[encounter_id].reset_index(drop=True)
            note_codes, note_position = np.unique(group["note_source_row"], return_inverse=True)
            note_position_t = torch.from_numpy(note_position).to(device)
            chunk_matrix = torch.from_numpy(
                np.stack(group["chunk_features"].to_numpy()).astype(np.float32),
            ).to(device)
            with torch.no_grad():
                full_embedding, chunk_weight, note_weight = pool_encounter(
                    pooler, chunk_matrix, note_position_t, len(note_codes),
                    torch.ones((1, len(group)), dtype=torch.bool, device=device),
                )
                repooled_error = float((fused_probability(
                    model, ps_x_all[local],
                    model.text_projection(l2_normalize(full_embedding)),
                )[0] - level1["f_full"][local]).abs().max())
            pooling_error = float(np.abs(
                full_embedding[0].cpu().numpy()
                - np.asarray(stored.loc[encounter_id, "embedding_multiclass"], dtype=np.float32)
            ).max())
            text_perms = torch.from_numpy(
                antithetic_permutations(len(group), args.n_perm_text, rng),
            ).to(device)
            owen, present, absent, se = text_owen(
                model, pooler, chunk_matrix, note_position_t, len(note_codes),
                ps_x_all[local], ps_b, level1["f_structured"][local], level1["f_empty"][local],
                text_perms,
            )
            owen_np = owen.cpu().numpy()
            meta = group[["PATENCCSNID", "note_source_row", "note_index", "NOTE_TYPE2", "chunk_index", "num_chunks_total"]].copy()
            meta.insert(1, "outer_fold", fold)
            meta["chunk_attention_weight"] = chunk_weight[0].cpu().numpy()
            meta["note_attention_weight"] = note_weight[0].cpu().numpy()[note_position]
            chunk_rows.append(meta)
            for key, value in zip(chunk_arrays, (owen, present, absent, se)):
                chunk_arrays[key].append(value.cpu().numpy())

            efficiency_rows.append(pd.DataFrame({
                "PATENCCSNID": encounter_id, "outer_fold": fold, "class": MULTICLASS_ORDER,
                "phi_structured": level1["phi_structured"][local].cpu().numpy(),
                "sum_structured_owen": struct_sum[local],
                "phi_notes": level1["phi_notes"][local].cpu().numpy(),
                "sum_chunk_owen": owen_np.sum(0),
                "f_full_minus_f_empty": (level1["f_full"][local] - level1["f_empty"][local]).cpu().numpy(),
                "pooling_max_abs_error": pooling_error,
                "repooled_prob_max_abs_error": repooled_error,
            }))

            if encoder is None:
                continue
            pred_class = predicted[local]
            ranked = np.argsort(-owen_np[:, pred_class])[: args.n_top_chunks]
            for chunk_pos in ranked:
                if owen_np[chunk_pos, pred_class] <= 0:
                    continue
                row = group.iloc[chunk_pos]
                note = notes_text.iloc[int(row["note_source_row"])]
                if note["PATENCCSNID"] != encounter_id:
                    raise ValueError(f"note_source_row mismatch for {encounter_id}")
                pieces = chunk_text_fn(
                    str(note["NOTE_FULL_TEXT_CLEAN"]), tokenizer,
                    cache_args["max_length"], cache_args["overlap"],
                )
                if len(pieces) != int(row["num_chunks_total"]):
                    raise ValueError(f"Chunk reconstruction mismatch for {encounter_id}")
                segments = split_segments(pieces[int(row["chunk_index"])], args.max_segment_words)
                if len(segments) < 2:
                    continue
                segment_jobs.append({
                    "local": local, "chunk_pos": int(chunk_pos), "segments": segments,
                    "texts": [" ".join(segments)] + [
                        " ".join(segments[:j] + segments[j + 1:]) for j in range(len(segments))
                    ],
                    "note_position": note_position_t, "n_notes": len(note_codes),
                    "chunk_matrix": chunk_matrix, "meta": row,
                    "chunk_phi_pred": float(owen_np[chunk_pos, pred_class]),
                })

        if encoder is not None and segment_jobs:
            flat_texts = [text for job in segment_jobs for text in job["texts"]]
            encoded = encode_texts(flat_texts, tokenizer, encoder, device, args.encode_batch_size)
            offset = 0
            for job in segment_jobs:
                n_variants = len(job["texts"])
                new_chunks = torch.from_numpy(encoded[offset: offset + n_variants]).to(device)
                offset += n_variants
                chunk_batch = job["chunk_matrix"].expand(n_variants, -1, -1).clone()
                chunk_batch[:, job["chunk_pos"]] = new_chunks
                with torch.no_grad():
                    embedding, _, _ = pool_encounter(
                        pooler, chunk_batch, job["note_position"], job["n_notes"],
                        torch.ones(chunk_batch.shape[:2], dtype=torch.bool, device=device),
                    )
                    probability = fused_probability(
                        model, ps_x_all[job["local"]],
                        model.text_projection(l2_normalize(embedding)),
                    ).cpu().numpy()
                delta = probability[0] - probability[1:]
                local = job["local"]
                position = test_idx[local]
                for j, segment in enumerate(job["segments"]):
                    segment_rows.append({
                        "PATENCCSNID": encounter_ids[position], "outer_fold": fold,
                        "true_class": MULTICLASS_ORDER[target[position]],
                        "predicted_class": MULTICLASS_ORDER[predicted[local]],
                        "note_source_row": int(job["meta"]["note_source_row"]),
                        "NOTE_TYPE2": job["meta"]["NOTE_TYPE2"],
                        "chunk_index": int(job["meta"]["chunk_index"]),
                        "chunk_owen_phi_predicted_class": job["chunk_phi_pred"],
                        "segment_index": j, "n_segments": len(job["segments"]),
                        "segment_text": segment,
                        "reference_vs_cached_prob_abs_diff": float(
                            np.abs(probability[0] - level1["f_full"][local].cpu().numpy()).max()
                        ),
                        **{f"delta_{c}": float(delta[j, k]) for k, c in enumerate(MULTICLASS_ORDER)},
                    })
            del encoder
            torch.cuda.empty_cache()

    # ── Assemble outputs ────────────────────────────────────────────────────
    encounters = pd.DataFrame(encounter_rows)
    encounters.to_csv(results_dir / "encounter_predictions_and_gate.csv", index=False)
    reproduction = pd.DataFrame(reproduction_rows)
    reproduction.to_csv(results_dir / "reproduction_check.csv", index=False)

    modality = _long_by_class(
        encounters[["PATID", "PATENCCSNID", "outer_fold", "true_class", "predicted_class"]],
        {key: np.concatenate(value) for key, value in arrays.items()},
    )
    modality.to_csv(results_dir / "modality_shapley.csv", index=False)

    structured_long = _long_by_class(
        pd.concat(structured_rows, ignore_index=True),
        {key: np.concatenate(value) for key, value in struct_arrays.items()},
    )
    structured_long = structured_long.rename(columns={"phi_owen": "shap_owen"})
    structured_long.to_csv(results_dir / "structured_owen_shap.csv", index=False)

    chunk_long = _long_by_class(
        pd.concat(chunk_rows, ignore_index=True),
        {key: np.concatenate(value) for key, value in chunk_arrays.items()},
    )
    chunk_long = chunk_long.rename(columns={"phi_owen": "shap_owen"})
    chunk_long.to_csv(results_dir / "text_chunk_owen_shap.csv", index=False)

    efficiency = pd.concat(efficiency_rows, ignore_index=True)
    efficiency["structured_gap"] = (efficiency["phi_structured"] - efficiency["sum_structured_owen"]).abs()
    efficiency["notes_gap"] = (efficiency["phi_notes"] - efficiency["sum_chunk_owen"]).abs()
    efficiency["total_gap"] = (
        efficiency["phi_structured"] + efficiency["phi_notes"] - efficiency["f_full_minus_f_empty"]
    ).abs()
    efficiency.to_csv(results_dir / "efficiency_check.csv", index=False)

    write_summaries(results_dir, encounters, modality, structured_long, chunk_long)
    if segment_rows:
        segments = pd.DataFrame(segment_rows)
        segments.to_csv(results_dir / "phi_text" / "text_segment_occlusion.csv", index=False)
        concept_attribution(segments).to_csv(results_dir / "text_concept_attribution.csv", index=False)

    summary = {
        "task": "flat_multiclass",
        "model": "M4 gated fusion (refit per outer fold from 05 best hyperparameters)",
        "class_order": list(MULTICLASS_ORDER),
        "source_fusion_results": str(fusion_dir),
        "folds_source": "data/folds.csv", "folds_sha256": FROZEN_FOLDS_SHA256,
        "embedding_variant": args.embedding_variant,
        "structured_features": len(feature_names),
        "structured_excluded_blocks": list(EXCLUDED_BLOCKS),
        "output_scale": "class probability (softmax of M4)",
        "value_function": "interventional; absent players replaced by outer-train background rows",
        "n_background_mean": float(np.mean([(fold_ids != f).sum() for f in args.folds])),
        "coalition_structure": {"structured": f"{len(feature_names)} features", "notes": "ClinicalBERT chunks"},
        "level1": "exact 2-player Shapley over {structured, notes}",
        "level2": "Owen values (permutation sampling, antithetic) summing to level-1 values",
        "level3": "leave-one-segment-out occlusion in top chunks; fold encoder re-encoding (bf16)",
        "n_perm_structured": args.n_perm_structured, "n_perm_text": args.n_perm_text,
        "n_top_chunks": args.n_top_chunks, "max_segment_words": args.max_segment_words,
        "reproduction": {
            "max_abs_prob_diff": float(reproduction["max_abs_prob_diff"].max()),
            "argmax_agreement": float(np.average(reproduction["argmax_agreement"], weights=reproduction["n"])),
        },
        "efficiency_max_abs_error": {
            "structured": float(efficiency["structured_gap"].max()),
            "notes": float(efficiency["notes_gap"].max()),
            "total": float(efficiency["total_gap"].max()),
            "pooling_embedding": float(efficiency["pooling_max_abs_error"].max()),
            "repooled_probability": float(efficiency["repooled_prob_max_abs_error"].max()),
        },
        "phi_text_warning": "phi_text/ contains raw clinical note segments (PHI).",
        "device": str(device),
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def write_summaries(results_dir, encounters, modality, structured_long, chunk_long):
    rows = []
    for modality_name in ("structured", "notes"):
        column = f"phi_{modality_name}"
        grouped = modality.groupby("class", sort=False)[column]
        for class_name, values in grouped:
            rows.append({
                "class": class_name, "modality": modality_name,
                "mean_abs_shap": values.abs().mean(), "mean_shap": values.mean(), "n": len(values),
            })
    importance = pd.DataFrame(rows)
    importance["share_of_abs"] = importance["mean_abs_shap"] / importance.groupby("class")["mean_abs_shap"].transform("sum")
    importance.to_csv(results_dir / "modality_importance_by_class.csv", index=False)

    own_class = modality[modality["class"] == modality["true_class"]].merge(
        encounters[["PATENCCSNID", "alpha_notes", "alpha_structured", "notes_magnitude_share"]],
        on="PATENCCSNID",
    )
    pred_class = modality[modality["class"] == modality["predicted_class"]]
    by_true = own_class.groupby("true_class", sort=False).agg(
        n=("PATENCCSNID", "size"),
        alpha_notes=("alpha_notes", "mean"),
        alpha_structured=("alpha_structured", "mean"),
        notes_magnitude_share=("notes_magnitude_share", "mean"),
        shap_notes_on_true_class=("phi_notes", "mean"),
        shap_structured_on_true_class=("phi_structured", "mean"),
    ).reindex(MULTICLASS_ORDER).reset_index()
    pred_abs = pred_class.assign(
        abs_notes=pred_class["phi_notes"].abs(), abs_structured=pred_class["phi_structured"].abs(),
    ).groupby("true_class")[["abs_notes", "abs_structured"]].mean()
    by_true["abs_shap_notes_on_predicted_class"] = by_true["true_class"].map(pred_abs["abs_notes"])
    by_true["abs_shap_structured_on_predicted_class"] = by_true["true_class"].map(pred_abs["abs_structured"])
    overall = {
        "true_class": "all", "n": len(encounters),
        "alpha_notes": encounters["alpha_notes"].mean(),
        "alpha_structured": encounters["alpha_structured"].mean(),
        "notes_magnitude_share": encounters["notes_magnitude_share"].mean(),
        "shap_notes_on_true_class": own_class["phi_notes"].mean(),
        "shap_structured_on_true_class": own_class["phi_structured"].mean(),
        "abs_shap_notes_on_predicted_class": pred_class["phi_notes"].abs().mean(),
        "abs_shap_structured_on_predicted_class": pred_class["phi_structured"].abs().mean(),
    }
    pd.concat([by_true, pd.DataFrame([overall])], ignore_index=True).to_csv(
        results_dir / "gate_vs_shap_by_true_class.csv", index=False,
    )

    feature = structured_long.groupby(["feature", "block", "class"], sort=False)["shap_owen"].agg(
        mean_abs_shap=lambda v: v.abs().mean(), mean_shap="mean",
    ).reset_index()
    feature["rank_in_class"] = feature.groupby("class")["mean_abs_shap"].rank(ascending=False, method="first").astype(int)
    feature.sort_values(["class", "rank_in_class"]).to_csv(
        results_dir / "structured_feature_importance.csv", index=False,
    )
    block = structured_long.groupby(["PATENCCSNID", "block", "class"])["shap_owen"].sum().reset_index()
    block.groupby(["block", "class"])["shap_owen"].agg(
        mean_abs_shap=lambda v: v.abs().mean(), mean_shap="mean",
    ).reset_index().to_csv(results_dir / "structured_block_importance.csv", index=False)

    note_level = chunk_long.groupby(
        ["PATENCCSNID", "outer_fold", "note_source_row", "note_index", "NOTE_TYPE2", "class"], sort=False,
    ).agg(
        shap_owen=("shap_owen", "sum"), n_chunks=("chunk_index", "size"),
        note_attention_weight=("note_attention_weight", "first"),
    ).reset_index()
    note_level.to_csv(results_dir / "text_note_owen_shap.csv", index=False)
    note_type = note_level.groupby(["PATENCCSNID", "NOTE_TYPE2", "class"])["shap_owen"].sum().reset_index()
    note_type.groupby(["NOTE_TYPE2", "class"]).agg(
        n_encounters=("PATENCCSNID", "nunique"),
        mean_abs_shap=("shap_owen", lambda v: v.abs().mean()),
        mean_shap=("shap_owen", "mean"),
    ).reset_index().to_csv(results_dir / "text_note_type_importance.csv", index=False)


def concept_attribution(segments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for concept, pattern in CONCEPT_LEXICON.items():
        hit = segments["segment_text"].str.contains(pattern, case=False, regex=True)
        subset = segments[hit]
        for class_name in MULTICLASS_ORDER:
            column = f"delta_{class_name}"
            predicted = subset[subset["predicted_class"] == class_name]
            rows.append({
                "concept": concept, "class": class_name,
                "n_segments": int(len(subset)),
                "n_encounters": int(subset["PATENCCSNID"].nunique()),
                "mean_delta_all": subset[column].mean() if len(subset) else np.nan,
                "n_segments_predicted_class": int(len(predicted)),
                "n_encounters_predicted_class": int(predicted["PATENCCSNID"].nunique()),
                "mean_delta_predicted_class": predicted[column].mean() if len(predicted) else np.nan,
                "sem_delta_predicted_class": (
                    predicted[column].std() / math.sqrt(len(predicted)) if len(predicted) > 1 else np.nan
                ),
            })
    return pd.DataFrame(rows)
