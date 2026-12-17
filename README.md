# Multimodal phenotyping of opioid-related problems, overdose, and intent from structured electronic health records and clinical notes

Code for the paper above. For each hospital encounter we predict one of four phenotypes:
**not opioid-related**, **opioid-related without overdose**, **unintentional overdose**, or
**intentional overdose**. The predictions come from structured EHR features, clinical notes
(ClinicalBERT, zero-shot LLMs), and fusions of the two.

> **Data.** The study uses restricted EHR data that cannot be shared. This repository contains
> code only: no data, model weights, or results. Data access is described in the paper.

## Repository layout

```
notebooks/   step-by-step analyses: preprocessing, features, statistics, and result figures
scripts/     long-running training / evaluation jobs (GPU, run in the background)
src/         shared Python code used by the notebooks and scripts
config/      zero-shot prompt and fusion-benchmark settings
data/        empty folder layout; put your data here (git-ignored)
```

`models/`, `results/` and `logs/` are created locally and are git-ignored.

## 1. Setup

```bash
conda create -n oud python=3.10 -y && conda activate oud
pip install -r requirements.txt
```

The zero-shot LLM step uses vLLM in a **separate** environment (Python 3.12):

```bash
conda create -n oud-llm python=3.12 -y && conda activate oud-llm
pip install -r requirements-llm.txt
```

Download the pretrained models into `models/` (Mistral requires accepting its license on Hugging Face):

```bash
huggingface-cli download medicalai/ClinicalBERT          --local-dir models/ClinicalBERT
huggingface-cli download mistralai/Mistral-7B-Instruct-v0.2 --local-dir models/BASE_MISTRAL_7B_INSTRUCT_V0_2
huggingface-cli download openai/gpt-oss-20b              --local-dir models/BASE_GPT_OSS_20B
```

A CUDA GPU is needed for the ClinicalBERT, fusion, and LLM steps.

## 2. Put the data in place

```
data/raw/RID456_Demographics.csv
data/raw/RID456_Encounters.csv
data/raw/RID456_EncounterDiagnoses.csv
data/raw/RID456_CurrentMeds.csv
data/raw/RID456_MedicationAdmin.csv
data/raw/RID456_Notes.csv
data/processed/ground truth/HEAL_ground_truth.csv     # chart-review annotations
```

## 3. Reproduce, step by step

Run everything from the repository root. Open the notebooks in Jupyter (`jupyter lab`) and run
all cells. `bash scripts/...sh` commands start the job in the background and write a log to
`logs/`. Wait for each step to finish before starting the next one.

| Step | Run | What it does |
|---|---|---|
| 1 | `notebooks/00_1_data_preprocessing.ipynb` | Cleans the raw EHR tables and notes; builds the four-class labels |
| 2 | `notebooks/00_2_feature_engineering.ipynb` | Builds the 74 structured features and the analysis cohort (721 encounters, 695 patients), and freezes the patient-level 5-fold split in `data/folds.csv` (the notebook checks its SHA-256 against the paper's split) |
| 3 | `notebooks/00a_population_characteristics_tableone.ipynb`, `notebooks/00c_ground_truth_comparison.ipynb` | Table 1; chart review vs ICD-10 labels |
| 4 | `bash scripts/models/structured_features/run_multiclass_baseline.sh --xgb-device cuda`<br>`bash scripts/models/structured_features/run_multilabel_baseline.sh --xgb-device cuda` | Structured LR / RF / XGBoost baselines (four-class and hierarchical). View with notebooks `01`, `02` |
| 5 | `python scripts/models/note_clinicalbert_pretrained/01_clinicalbert_embedding.py`<br>`python scripts/models/note_clinicalbert_pretrained/02_chunk_pooling.py`<br>`python scripts/models/note_clinicalbert_pretrained/03_encounter_pooling.py` | Frozen ClinicalBERT note embeddings (baseline) |
| 6 | `bash scripts/models/note_clinicalbert_finetune/run_multiclass_outer_cv.sh --xgb-device cuda`<br>`python scripts/models/note_clinicalbert_finetune/run_outer_cv.py --xgb-device cuda` | ClinicalBERT task-adapted inside each outer fold, plus attention pooling (four-class and hierarchical). View with notebooks `03`, `04` |
| 7 | `bash scripts/models/multimodal_fusion/run_multiclass_fusion.sh --xgb-device cuda`<br>`bash scripts/models/multimodal_fusion/run_multilabel_fusion.sh --xgb-device cuda`<br>`python scripts/models/multimodal_fusion/07_explain_multiclass_gated_fusion.py` | Fusion models M0–M4 and SHAP of the gated fusion. View with notebooks `05`, `06`, `07` |
| 8 | `python scripts/models/note_llm_zero_shot/01_freeze_encounter_inputs.py`<br>`PYTHON_BIN=<oud-llm python> bash scripts/models/note_llm_zero_shot/run_zero_shot.sh mistral`<br>`PYTHON_BIN=<oud-llm python> bash scripts/models/note_llm_zero_shot/run_zero_shot.sh gpt_oss --context-limit 131072`<br>`python scripts/models/note_llm_zero_shot/03_evaluate_zero_shot.py` | Zero-shot LLM baselines. View with notebook `08` |
| 9 | see notebook `09_multimodal_fusion_benchmark.ipynb` (scripts `00`–`06` in `scripts/models/multimodal_fusion_benchmark/`) | Main benchmark: late fusion (L0/L1/L2) and neural fusion on the same folds and bootstrap |
| 10 | `python scripts/interpretability/01_export_l2_interpretability.py`<br>`python scripts/interpretability/02_structured_base_model_treeshap.py`<br>`python scripts/interpretability/03_link_base_model_artifacts.py`<br>`python scripts/interpretability/04_l2_note_text_attribution.py --n-perm 512` | Interpretability of the final L2 stacking model. View with notebook `12` |
| 11 | `notebooks/13_supplementary_subgroup_and_note_truncation.ipynb` | Supplementary subgroup and note-truncation tables |

Each result notebook starts with the exact command that produces its inputs. All outputs go to
`results/<notebook name>/`.

Notes:
- Every model reads the same frozen split `data/folds.csv` and refuses to run if its SHA-256 differs.
- Random seeds are fixed (`random_state = 42`). GPU non-determinism can still cause small numeric differences.
- If Optuna fails with an sqlite/ABI error inside conda, run with `LD_LIBRARY_PATH=$CONDA_PREFIX/lib`.

## Citation

If you use this code, please cite the paper (citation will be added on publication).

## License

[MIT](LICENSE)
