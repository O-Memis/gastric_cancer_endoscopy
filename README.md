# Gastric Cancer Endoscopy Classification (EndoWLI-NBI)

4-class classification of the gastric precancerous cascade (EGC / HGIN / LGIN / IM&CG)
on the EndoWLI-NBI ME-NBI dataset (Wang et al., Scientific Data 13:1307, 2026,
DOI 10.1038/s41597-026-07567-8). 

## Contents of this folder

- `gastric_cancer_<model>.py` — one unified notebook-style training script per model version
  (e.g. `gastric_cancer_vit.py`). Run top-to-bottom in Spyder (`#%%` cells) or as a script.
- `data/` — EndoWLI-NBI dataset, read-only (`<CLASS>/<YEAR>/<PATIENT>/*.jpg` + `metadata.csv`).
- `mlflow/` — single local mlflow tracking store for all runs (auto-created).

## How to run

1. Open `gastric_cancer_vit.py` in Spyder with the conda-base interpreter
   (`C:\ProgramData\anaconda3\python.exe`).
2. Adjust the `#%% 2) Settings` block if needed (`model_name`, `use_cv`,
    `use_balanced_weights`, `use_3class`).
3. Run all cells. Metrics (macro + micro), confusion matrix, classification report and
   GT-vs-prediction overlays are logged to `mlflow/`; the patient-wise split is persisted
   to `../logs/splits/` and shared by all model versions.

View results: `mlflow server --backend-store-uri file:///<this folder>/mlflow --port 5000`

## Evaluation modes

- `use_cv = False` runs the fixed, patient-wise 80/10/10 holdout for quick model screening.
   The validation split controls early stopping; the test score is exploratory when several
   models are compared.
- `use_cv = True` runs patient-wise 5-fold `StratifiedKFold`. Each fold is trained for the
   configured fixed number of epochs and evaluated on its held-out patients. Fold assignments
   are persisted and shared across model runs; mean, standard deviation, median, and range are
   logged.
- `use_balanced_weights = True` uses inverse-frequency `WeightedRandomSampler` sampling on
   training images. `False` uses ordinary shuffled batches at the natural class frequencies.
   Both modes use unweighted cross-entropy; the setting changes the training sample
   distribution, not the validation/test distribution. Both draw the same number of image
   samples per epoch as the training set contains. Unbalanced mode sees each training image once
   per epoch; balanced mode samples with replacement, so images may repeat and others may be
   skipped during an epoch. The source dataset is not reduced or modified. Run both modes as
   separate MLflow runs.

The paper reports balanced-weight and unbalanced-weight results, but does not specify the
sampling or loss implementation in its methods text. The cloned authors' `train.py` computes
inverse-frequency image weights and constructs a `WeightedRandomSampler`, but does not pass the
sampler to its training `DataLoader`; its `class_weights_tensor` is also not passed to
`CrossEntropyLoss()`. As written, that code trains at natural class frequencies. This script's
balanced mode is an explicit inverse-frequency image sampler, not a confirmed reproduction of
the paper's unspecified balanced-weight method.

The quick holdout is intended for screening. Selecting models repeatedly on its test score
can overfit that split; report its results separately from the five-fold CV summary.
The paper describes nested five-fold CV (outer evaluation, inner model selection). This script
uses the project-selected single five-fold `StratifiedKFold` protocol, so its results support
consistent within-project model comparison but are not an exact protocol-matched reproduction.

## Rules

- Never split by image — always patient-wise (leakage). See `../AGENTS.md` and `../logs/KNOWLEDGE-BASE.md`.
- Do not modify `data/`. Do not install packages into conda base.
