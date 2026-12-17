"""Evaluate zero-shot LLM predictions exactly like the ClinicalBERT notes models.

Reuses `metric_values()` and `group_bootstrap()` from
`note_clinicalbert_finetune/08_evaluate_multiclass_embeddings.py` (patient-grouped,
2000 resamples, seed 42) and appends the LLM rows to the ClinicalBERT pooled table.
Run in the `heal-mm` env after 02_run_zero_shot.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from oud_utils import MULTICLASS_ORDER, load_multiclass_cohort  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "clinicalbert_eval",
    PROJECT_ROOT / "scripts" / "models" / "note_clinicalbert_finetune" / "08_evaluate_multiclass_embeddings.py",
)
clinicalbert_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clinicalbert_eval)

MODELS = {
    "mistral": "Mistral-7B-Instruct-v0.2",
    "gpt_oss": "GPT-OSS-20B",
}
SCORE_COLUMNS = [f"score_{label}" for label in MULTICLASS_ORDER]
RESULTS_DIR = PROJECT_ROOT / "results" / "08_multiclass_zero_shot_llm"
CLINICALBERT_TABLE = (
    PROJECT_ROOT / "results" / "03_multiclass_prediction_clinicalbert" / "table2_pooled_metrics.csv"
)
ADAPTATION = {
    "pretrained": "Frozen pretrained",
    "task_adapted_multiclass": "Fine-tuned",
    "auto": "Fine-tuned",
    "zero_shot_llm": "Zero-shot",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate zero-shot LLM predictions")
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_predictions(path: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.read_csv(path, dtype={"PATENCCSNID": str, "PATID": str})
    if predictions["PATENCCSNID"].duplicated().any():
        raise ValueError(f"{path}: duplicate encounters")
    if set(predictions["PATENCCSNID"]) != set(cohort["PATENCCSNID"]):
        raise ValueError(f"{path}: encounter set differs from the 721-encounter cohort")
    merged = cohort[["PATENCCSNID", "PATID", "multiclass_label", "class_id"]].merge(
        predictions, on="PATENCCSNID", how="left", validate="one_to_one", suffixes=("", "_pred"),
    )
    if (merged["PATID"] != merged["PATID_pred"]).any() or (merged["multiclass_label"] != merged["true_class"]).any():
        raise ValueError(f"{path}: PATID or true_class disagree with the cohort")
    scores = merged[SCORE_COLUMNS].to_numpy()
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f"{path}: scores must be finite and sum to 1")
    return merged


def subgroup_metrics(target, scores):
    prediction = scores.argmax(axis=1)
    values = clinicalbert_eval.metric_values(target, scores)
    return {
        "N": int(len(target)),
        **{f"n_{label}": int((target == k).sum()) for k, label in enumerate(MULTICLASS_ORDER)},
        "Macro OVR AUROC": values["Macro OVR AUROC"],
        "Accuracy": values["Accuracy"],
        "Balanced accuracy": values["Balanced accuracy"],
        "Macro F1": values["Macro F1"],
        "Predicted distribution": json.dumps(
            {label: int((prediction == k).sum()) for k, label in enumerate(MULTICLASS_ORDER)}
        ),
    }


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    cohort, _ = load_multiclass_cohort(
        PROJECT_ROOT / "data" / "processed" / "feature" / "structured",
        PROJECT_ROOT / "data" / "processed" / "ground truth" / "ground_truth_labels.parquet",
    )
    cohort["PATENCCSNID"] = cohort["PATENCCSNID"].astype(str)
    cohort["PATID"] = cohort["PATID"].astype(str)

    pooled_rows, confusion_rows, qc_rows, evaluated = [], [], [], []
    for model_key, display_name in MODELS.items():
        path = results_dir / f"{model_key}_zero_shot_predictions.csv"
        if not path.exists():
            print(f"Skipping {model_key}: {path} not found")
            continue
        frame = load_predictions(path, cohort)
        target = frame["class_id"].to_numpy()
        scores = frame[SCORE_COLUMNS].to_numpy()
        groups = frame["PATID"].to_numpy()

        metrics = clinicalbert_eval.metric_values(target, scores)
        bootstrap = clinicalbert_eval.group_bootstrap(
            target, scores, groups, args.bootstrap_n, args.random_state,
        )
        pooled_rows.append({
            "Family": "zero_shot_llm",
            "Strategy": model_key,
            "Label": f"{display_name} (zero-shot)",
            "Model": display_name,
            "N": len(target),
            "Mean inner-CV Macro OVR AUROC": np.nan,
            **metrics,
            "AUROC 95%CI": (
                f"[{bootstrap['Macro OVR AUROC'].quantile(0.025):.3f}, "
                f"{bootstrap['Macro OVR AUROC'].quantile(0.975):.3f}]"
            ),
            "AUPRC 95%CI": (
                f"[{bootstrap['Macro OVR AUPRC'].quantile(0.025):.3f}, "
                f"{bootstrap['Macro OVR AUPRC'].quantile(0.975):.3f}]"
            ),
        })

        matrix = confusion_matrix(target, scores.argmax(axis=1), labels=np.arange(len(MULTICLASS_ORDER)))
        for true_id, true_label in enumerate(MULTICLASS_ORDER):
            for predicted_id, predicted_label in enumerate(MULTICLASS_ORDER):
                confusion_rows.append({
                    "Family": "zero_shot_llm",
                    "Strategy": model_key,
                    "Model": display_name,
                    "true_class_id": true_id,
                    "true_class": true_label,
                    "predicted_class_id": predicted_id,
                    "predicted_class": predicted_label,
                    "count": int(matrix[true_id, predicted_id]),
                    "row_proportion": float(matrix[true_id, predicted_id] / max(matrix[true_id].sum(), 1)),
                })

        for group_name, mask in (
            ("all", np.ones(len(frame), dtype=bool)),
            ("n_windows=1", frame["n_windows"].to_numpy() == 1),
            ("n_windows>1", frame["n_windows"].to_numpy() > 1),
        ):
            if mask.any():
                qc_rows.append({
                    "Model": display_name,
                    "Subgroup": group_name,
                    **subgroup_metrics(target[mask], scores[mask]),
                })
        evaluated.append(model_key)

    if not evaluated:
        raise FileNotFoundError("No zero-shot prediction files found")

    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(results_dir / "table_zero_shot_pooled_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(results_dir / "table_zero_shot_confusion_matrix.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(results_dir / "table_zero_shot_window_qc.csv", index=False)

    combined = pd.concat([pd.read_csv(CLINICALBERT_TABLE), pooled], ignore_index=True)
    combined.insert(3, "Adaptation", combined["Family"].map(ADAPTATION))
    combined.to_csv(results_dir / "table_clinical_notes_with_zero_shot_llm.csv", index=False)

    (results_dir / "evaluation_summary.json").write_text(json.dumps({
        "models": evaluated,
        "n_encounters": int(len(cohort)),
        "n_patients": int(cohort["PATID"].nunique()),
        "metrics_source": "08_evaluate_multiclass_embeddings.metric_values / group_bootstrap",
        "bootstrap": {"unit": "PATID", "n": args.bootstrap_n, "seed": args.random_state},
        "prediction_rule": "argmax of encounter-level normalized class scores",
    }, indent=2))
    print(pooled[[
        "Model", "Macro OVR AUROC", "Macro OVR AUPRC", "Balanced accuracy", "Macro F1",
        "AUROC 95%CI", "AUPRC 95%CI",
    ]].to_string(index=False))
    print(pd.DataFrame(qc_rows).to_string(index=False))


if __name__ == "__main__":
    main()
