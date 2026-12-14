# Gastric Cancer Endoscopy Classification (EndoWLI-NBI)

This project trains deep-learning classifiers that assign magnifying narrow-band imaging
(ME-NBI) endoscopy images of the stomach to one of four stages of the gastric precancerous
cascade: early gastric cancer (EGC), high-grade intraepithelial neoplasia (HGIN), low-grade
intraepithelial neoplasia (LGIN), and intestinal metaplasia with chronic gastritis (IM&CG). <br>
The task is a computer-aided diagnosis (CAD) classification task: each image receives one
of the four labels, and no lesion is localized. <br>
The dataset is EndoWLI-NBI (Wang et al.,
*Scientific Data* 13:1307, 2026, DOI 10.1038/s41597-026-07567-8), in which every image
is linked to a biopsy-confirmed histopathological diagnosis. <br><br>

## Contents of this folder

- `gastric_cancer_vit.py.py` — one unified, notebook-style training script per model
  version.
- `data/` — the EndoWLI-NBI dataset. Not published to this remote repository.
- `mlflow/` — a single local MLflow tracking store for all runs of this project. Not yet published to the remote repository. <br><br>

## Dataset summary

- 11,971 JPEG images from 868 patients, collected 2014–2021 at one hospital with an
  Olympus GIF-H260Z endoscope. Images are organized as `data/<CLASS>/<YEAR>/<PATIENT>/`.
- Class frequencies (images / patients): EGC 1,007 / 167; HGIN 627 / 125; LGIN 4,819 / 430;
  IM&CG 5,518 / 146 (2018–2021 only). The classes are therefore imbalanced, with roughly
  nine times more IM&CG than HGIN images.
- Original frames were 1920×1080 or 1440×1080 pixels; black borders and on-screen text were
  cropped by the dataset authors, so released image resolutions vary.
- Labels are assigned at the patient/procedure level, so a few images may show adjacent
  mucosa rather than the diagnosed lesion (a "weakly labeled" dataset). Splitting is
  therefore always performed per patient, never per image, to avoid data leakage.
- `metadata.csv` contains per-patient label, anonymized ID, sex, age group, device, and
  examination date. <br><br>

## The experiments

All runs use the same experimental protocol: seed 42, persisted patient-wise splits
(`../logs/splits/`), the dataset authors' augmentation and normalization, and reporting of
accuracy plus macro- and micro-averaged precision, recall, and F1 (macro averages treat
each class equally; micro averages weight each image equally). "Balanced" means training
batches are resampled with inverse class frequencies; "unbalanced" means natural class
frequencies. <br>
Every parameter, per-epoch metric, plot, weight file, and report is logged to
the run's artifacts in `mlflow/`. <br>

| Run (model / image size) | Regime | Evaluation | Key settings | Accuracy | Macro P / R / F1 |
|---|---|---|---|---|---|
| ViT-Small / 224 | balanced | holdout 80/10/10 | ep 100, bs 16 | 0.8865 (test) | 0.7430 / 0.7171 / 0.7279 |
| ViT-Small / 224 | balanced | 5-fold CV | ep 100, bs 16 | 0.8934 ± 0.0094 mean | 0.7588 / 0.7222 / 0.7354 (means) |
| ViT-Small / 384 | balanced | holdout 80/10/10 | ep 100, bs 16 | 0.9061 (test) | 0.7865 / 0.7743 / 0.7798 |
| ViT-Small / 224 | unbalanced | holdout 80/10/10 | ep 100, bs 16 | 0.8889 (test) | 0.7580 / 0.7397 / 0.7462 |
| ViT-Small / 224 | unbalanced | holdout 80/10/10 | ep 100, bs 32 | 0.8998 (test) | 0.7709 / 0.7293 / 0.7470 |
| ViT-Small / 224 | unbalanced | 5-fold CV | ep 60, bs 32 | 0.9036 ± 0.0098 mean | 0.7744 / 0.7456 / 0.7569 (means) |
| ViT-Small / 384 | balanced | 5-fold CV | ep 60, bs 32 | 0.9090 ± 0.0102 mean | 0.7861 / 0.7653 / 0.7732 (means) |

<br><br>

## Comparison with the source article

The article reports median (range) over five patient-wise folds, while our runs below are
reported as mean ± standard deviation over the same five folds. Its best 4-class results
were obtained with MobileNet. <br>
CV rows below are directly comparable; holdout rows are
single-split screening results. <br>

| Setting | Article's (MobileNet, 5-fold CV) acc / F1-macro | This work (5-fold CV, mean ± SD) acc / F1-macro |
|---|---|---|
| 4-class, balanced sampling | 86.04 (83.93–87.08) / 70.80 | **0.9090 ± 0.0102 / 0.7732 ± 0.0264** (ViT-Small/384) |
| 4-class, unbalanced sampling | 88.49 (86.58–90.43) / 67.30 | **0.9036 ± 0.0098 / 0.7569 ± 0.0309** (ViT-Small/224) |
| 3-class (EGC+HGIN merged), unbalanced | 93.67 / 92.17 | not yet run |

<br>

Caveat: The runs use 60–100 epochs and AdamW (lr 1e-4, batch 32), whereas the article used
25 epochs and Adam (lr 1e-3, batch 32); metric definitions and the patient-wise CV protocol
match. The 3-class ablation is planned. <br><br>

## Evaluation modes

- `use_cv = False`: a fixed patient-wise 80/10/10 holdout is used for quick screening
  (train / validation / test). Early stopping uses the validation split.
- `use_cv = True`: patient-wise stratified 5-fold cross-validation; each fold is trained
  for the configured number of epochs and evaluated on its held-out patients. Fold
  assignments are persisted and shared across runs; mean, standard deviation, median, and
  range are logged. Use `epochs = 25` at 384 px input to keep a CV run within ~8–9 hours.
- `use_balanced_weights`: `True` resamples training batches with inverse class frequencies;
  `False` uses the natural class frequencies. Both modes are logged as separate MLflow
  runs so the two regimes can be compared, as in the article. <br><br>

## How to run

1. Open `gastric_cancer_vit.py` in Spyder with the conda-base interpreter
   (`C:\ProgramData\anaconda3\python.exe`).
2. Adjust the `#%% 2) Settings` block (`model_name`, `img_size`, `use_cv`,
   `use_balanced_weights`, `use_3class`, `epochs`, `batch_size`).
3. Run the cells top-to-bottom. All outputs — metrics, confusion matrices, classification
   reports, GT-vs-prediction overlays, best weights, and CV plots — are written into the
   run's `artifacts/` folder inside `mlflow/`.

View the logged runs with:
`mlflow server --backend-store-uri file:///<this folder>/mlflow --port 5000`
