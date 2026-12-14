"""
GASTRIC CANCER ENDOSCOPY CLASSIFICATION - ViT (timm, PyTorch)

4-class classification of the gastric precancerous cascade on the EndoWLI-NBI
ME-NBI dataset 

Expected layout (paths are resolved relative to this file):
    gastric_cancer_endoscopy/
        gastric_cancer_vit.py     <- this file
        data/                     <- EndoWLI-NBI, read-only: <CLASS>/<YEAR>/<PATIENT>/*.jpg + metadata.csv
        mlflow/                   <- generated automatically, single local tracking store for ALL runs
    logs/
        splits/                   <- persisted patient-wise split files (shared by all model versions)

Run top-to-bottom in Spyder (cell markers #%%), or as a script.
"""



#%% 1) Imports

import os
import random
import pathlib
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import timm
import mlflow

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)




#%% 2) Settings

# Reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



# Paths (relative to this file)
BASE_DIR = pathlib.Path(__file__).resolve().parent                 # gastric_cancer_endoscopy/
DATA_DIR = BASE_DIR / "data"
MLFLOW_DIR = BASE_DIR / "mlflow"
SPLITS_DIR = BASE_DIR.parent / "logs" / "splits"   # logs/ holds knowledge & split files only, no code outputs
MLFLOW_DIR.mkdir(exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def artifact_dir():
    """Directory of the ACTIVE mlflow run's artifacts (files saved here are the run's artifacts).
    No other output location is used: code outputs live only inside mlflow runs."""
    from urllib.parse import urlparse, unquote
    return pathlib.Path(unquote(urlparse(mlflow.active_run().info.artifact_uri).path).lstrip("/"))



# Data
label_mapping = {"EGC": 0, "HGIN": 1, "LGIN": 2, "IM&CG": 3}
classes = ["EGC", "HGIN", "LGIN", "IM&CG"]


use_3class = False            # optional 3-class run: EGC+HGIN merged into one class
if use_3class:
    remap_3class = {0: 0, 1: 0, 2: 1, 3: 2}   # EGC,HGIN -> 0; LGIN -> 1; IM&CG -> 2
    classes = ["EGC+HGIN", "LGIN", "IM&CG"]
num_classes = len(classes)



# ----Splitting: patient-wise (never image-wise) to avoid leakage
use_cv = True               
n_folds = 5
test_fraction = 0.10
val_fraction = 0.10



# Balanced sampling changes the training image distribution, the loss stays unweighted.
use_balanced_weights = True
weight_mode = "balanced_weights" if use_balanced_weights else "unbalanced_weights"



# ----Model 
model_name = "vit_small_patch16_384"   # pretrained weights are 224px; img_size below adapts them (timm interpolates pos-embeddings)
pretrained = True



# ----Optimization
epochs = 60
batch_size = 32               # benchmarked peak ~4.4 GB VRAM allocated with 384 image-size model
lr = 1e-4
weight_decay = 1e-4
patience = 30                 # early stopping on validation macro-F1
min_best_epoch = 25           # best-val checkpoint is only accepted when epoch > min_best_epoch (no premature weights)



# ----Image size / normalization 
img_size = 384
norm_mean = [0.5984658002853394, 0.3079698085784912, 0.24672217667102814]
norm_std = [0.19015902280807495, 0.14778202772140503, 0.11925168335437775]



# Device / workers (workers=0 keeps Spyder cell execution safe on Windows)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
workers = 0


# MLflow 
mlflow_tracking_uri = pathlib.Path(MLFLOW_DIR).as_uri()
mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment("gastric_cancer_endoscopy")


all_params = {"model_name": model_name, "pretrained": pretrained, "num_classes": num_classes,
              "epochs": epochs, "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
              "patience": patience, "min_best_epoch": min_best_epoch, "seed": seed, "use_cv": use_cv, "n_folds": n_folds,
              "test_fraction": test_fraction, "val_fraction": val_fraction,
              "use_balanced_weights": use_balanced_weights, "weight_mode": weight_mode,
              "use_3class": use_3class, "img_size": img_size,
              "norm_mean": str(norm_mean), "norm_std": str(norm_std),
              "device": device, "workers": workers}



print("CUDA available :", torch.cuda.is_available())
print("Device         :", device, "-", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("Model          :", model_name, "| pretrained:", pretrained, "| classes:", classes)
print("Mode           :", f"{n_folds}-fold StratifiedKFold" if use_cv else "single 80/10/10 split",
      "| weights:", weight_mode, "| 3-class:", use_3class)



#%% 3) Data import: patient table from the folder structure

class EndoWLINBIDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


def build_patient_table(data_dir):
    """One row per patient: patient_id, label, image paths. Patient = folder under <CLASS>/<YEAR>/."""
    rows = []
    for label_name, label_id in label_mapping.items():
        class_dir = data_dir / label_name
        for year_dir in sorted(class_dir.iterdir()):
            if not year_dir.is_dir():
                continue
            for patient_dir in sorted(year_dir.iterdir()):
                if not patient_dir.is_dir():
                    continue
                images = sorted(str(p) for p in patient_dir.glob("*") if p.is_file())
                rows.append({"patient_id": patient_dir.name, "label": label_id, "label_name": label_name, "images": images})
    return pd.DataFrame(rows)


patients_df = build_patient_table(DATA_DIR)
patients_df["label_final"] = patients_df["label"].map(remap_3class) if use_3class else patients_df["label"]

print(f"Patients: {len(patients_df)} | Images: {patients_df['images'].map(len).sum()}")
patients_df["n_images"] = patients_df["images"].map(len)
print(patients_df.groupby("label_name")["n_images"].agg(["count", "sum"]))




#%% 4) EDA sanity check

expected = {"EGC": 1007, "HGIN": 627, "LGIN": 4819, "IM&CG": 5518}
counts = patients_df.groupby("label_name")["n_images"].sum().to_dict()
for k, v in expected.items():
    assert counts.get(k) == v, f"{k}: expected {v} images, found {counts.get(k)}"
assert len(patients_df) == 868, f"expected 868 patients, found {len(patients_df)}"
print("Sanity check OK: 11,971 images / 868 patients")



#%% 5) Transforms, split, DataLoaders

def get_transforms(train=True):
    resize_to = max(256, img_size)   # crop size must not exceed the resized image
    tf = [transforms.Resize((resize_to, resize_to), antialias=True),
          transforms.RandomCrop(img_size) if train else transforms.CenterCrop(img_size)]
    if train:
        tf += [transforms.RandomHorizontalFlip(),
               transforms.RandomRotation(degrees=15),
               transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
               transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=15)]
    tf += [transforms.ToTensor(), transforms.Normalize(mean=norm_mean, std=norm_std)]
    return transforms.Compose(tf)


def make_split(patients_df):
    """Patient-wise stratified 80/10/10 split (shuffled, seed 42, same convention as the authors).
    Persisted to logs/splits/ and reused by every model version for comparability."""
    split_file = SPLITS_DIR / f"split_seed{seed}_{num_classes}class.csv"
    if split_file.exists():
        split_df = pd.read_csv(split_file)
        patients_df = patients_df.merge(
            split_df, on=["patient_id", "label"], how="left", validate="one_to_one")
        if patients_df["split"].isna().any():
            raise ValueError(f"Saved split is missing patients or labels: {split_file}")
        return patients_df

    y = patients_df["label_final"].values   # stratify on the final labels
    # test = one fold of a 10-fold stratified split (10%)
    skf_test = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(skf_test.split(np.zeros(len(y)), y))
    # val = one fold of a 9-fold split on the rest (1/9 of 90% = 10% of all)
    rest = patients_df.iloc[rest_idx]                      # keeps original indices
    skf_val = StratifiedKFold(n_splits=9, shuffle=True, random_state=seed)
    _, val_idx = next(skf_val.split(np.zeros(len(rest)), rest["label_final"].values))

    patients_df["split"] = "train"
    patients_df.loc[patients_df.index[test_idx], "split"] = "test"
    patients_df.loc[rest.index[val_idx], "split"] = "val"
    patients_df[["patient_id", "label", "split"]].to_csv(split_file, index=False)
    print(f"Split saved to {split_file}")
    return patients_df


def make_cv_splits(patients_df):
    """Persist patient-wise stratified fold assignments shared across model runs."""
    split_file = SPLITS_DIR / f"split_seed{seed}_stratified{n_folds}_{num_classes}class.csv"
    if split_file.exists():
        split_df = pd.read_csv(split_file)
        if "cv_fold" not in split_df.columns:
            raise ValueError(f"Saved CV split is missing fold assignments: {split_file}")
        cv_df = patients_df.merge(
            split_df, on=["patient_id", "label"], how="left", validate="one_to_one")
        if cv_df["cv_fold"].isna().any():
            raise ValueError(f"Saved CV split is missing patients or labels: {split_file}")
        return cv_df

    labels = patients_df["label_final"].values
    split_df = patients_df[["patient_id", "label"]].copy()
    split_df["cv_fold"] = -1
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        split_df.loc[patients_df.index[val_idx], "cv_fold"] = fold

    split_df.to_csv(split_file, index=False)
    print(f"CV split saved to {split_file}")
    return patients_df.merge(
        split_df, on=["patient_id", "label"], how="left", validate="one_to_one")


def expand_split(df_split):
    paths = [img for imgs in df_split["images"] for img in imgs]
    labels = [row["label_final"] for _, row in df_split.iterrows() for _ in row["images"]]
    return paths, labels


def make_loader(df_split, train, batch_size):
    paths, labels = expand_split(df_split)
    ds = EndoWLINBIDataset(paths, labels, transform=get_transforms(train=train))
    if train and use_balanced_weights:
        counts = np.bincount(labels, minlength=num_classes)
        class_w = len(labels) / np.maximum(counts, 1)
        sample_w = [class_w[l] for l in labels]
        sampler = WeightedRandomSampler(sample_w, len(sample_w), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=workers), class_w
    if train:
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers), None
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers), None


if not use_cv:
    patients_df = make_split(patients_df)
    print(patients_df.groupby("split")["n_images"].agg(patients="count", images="sum"))
    train_loader, class_w = make_loader(patients_df[patients_df["split"] == "train"], train=True, batch_size=batch_size)
    val_loader, _ = make_loader(patients_df[patients_df["split"] == "val"], train=False, batch_size=batch_size)
    test_loader, _ = make_loader(patients_df[patients_df["split"] == "test"], train=False, batch_size=batch_size)



#%% 6) Model definition 

model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes, img_size=img_size)

n_params = sum(p.numel() for p in model.parameters()) / 1e6

print(f"Model {model_name}: {n_params:.1f}M parameters")



#%% 7) Training and validation loops 

def compute_metrics(labels, preds):
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "precision_micro": precision_score(labels, preds, average="micro", zero_division=0),
        "recall_micro": recall_score(labels, preds, average="micro", zero_division=0),
        "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
    }


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.set_grad_enabled(train_mode):
            with torch.amp.autocast(
                    device_type="cuda" if device.startswith("cuda") else "cpu",
                    enabled=device.startswith("cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            if train_mode:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        preds = torch.max(outputs.detach(), 1)[1]
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        total_loss += loss.item() * inputs.size(0)
    m = compute_metrics(all_labels, all_preds)
    m["loss"] = total_loss / len(loader.dataset)
    return m


def train_with_early_stopping(model, train_loader, val_loader, weights_path, log_epoch_metrics=False):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    best_f1, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    for epoch in range(epochs):
        tr = run_epoch(model, train_loader, criterion, optimizer, scaler)
        va = run_epoch(model, val_loader, criterion)
        scheduler.step()
        if log_epoch_metrics:
            mlflow.log_metrics({f"train_{k}": v for k, v in tr.items()}, step=epoch)
            mlflow.log_metrics({f"val_{k}": v for k, v in va.items()}, step=epoch)
            print(f"Epoch {epoch+1:3d}/{epochs} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} | "
                  f"val loss {va['loss']:.4f} acc {va['accuracy']:.4f} f1_macro {va['f1_macro']:.4f}")
        if epoch + 1 <= min_best_epoch:
            continue  # before the threshold: no checkpoint saved, no early-stopping counting
        if va["f1_macro"] > best_f1:
            best_f1, best_epoch, bad_epochs = va["f1_macro"], epoch + 1, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, weights_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if log_epoch_metrics:
                    print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is None:
        raise RuntimeError(f"No epoch > {min_best_epoch} improved val macro-F1; no checkpoint produced.")
    model.load_state_dict(best_state)
    return model, best_epoch


def train_single_split(run_name):
    # one mlflow run per execution: this run stays open through cells 8-9 and is ended there
    mlflow.start_run(run_name=run_name)
    mlflow.log_params({**all_params, "params_M": round(n_params, 1)})
    weights_dir = artifact_dir() / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "best_model.pt"
    trained_model, best_epoch = train_with_early_stopping(
        model, train_loader, val_loader, weights_path=weights_path, log_epoch_metrics=True)
    mlflow.log_metric("best_epoch", best_epoch)
    return trained_model


def train_for_epochs(model, train_loader, n_epochs):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    for _ in range(n_epochs):
        run_epoch(model, train_loader, criterion, optimizer, scaler)
        scheduler.step()
    return model


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


if not use_cv:
    run_name = (f"{model_name}{'_3class' if use_3class else ''}_{weight_mode}_"
                f"{datetime.now():%Y%m%d_%H%M%S}")
    model = train_single_split(run_name)



#%% 8) Final evaluation: macro + micro metrics, confusion matrix

def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def final_evaluation(model, loader, tag):
    labels, preds = evaluate(model, loader)
    m = compute_metrics(labels, preds)
    print(f"\n[{tag}] overall accuracy {m['accuracy']:.4f} | "
          f"macro P/R/F1 {m['precision_macro']:.4f}/{m['recall_macro']:.4f}/{m['f1_macro']:.4f} | "
          f"micro P/R/F1 {m['precision_micro']:.4f}/{m['recall_micro']:.4f}/{m['f1_micro']:.4f}")
    print(classification_report(labels, preds, target_names=classes, zero_division=0))
    cm = confusion_matrix(labels, preds)
    figures_dir = artifact_dir() / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    cm_path = figures_dir / f"confusion_matrix_{tag}.png"
    plot_confusion(cm, f"Confusion matrix ({tag}) - {model_name}", cm_path)
    return m, cm, cm_path, (labels, preds)


if not use_cv:
    # same mlflow run as training (started in cell 7); files are saved directly into the run's artifacts
    test_metrics, test_cm, cm_path, (test_labels, test_preds) = final_evaluation(model, test_loader, "test")
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    reports_dir = artifact_dir() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "classification_report_test.txt"
    report_path.write_text(classification_report(test_labels, test_preds, target_names=classes, zero_division=0))



#%% 9) GT-vs-prediction overlays on test images


if not use_cv:
    from PIL import Image
    df_test = patients_df[patients_df["split"] == "test"]
    paths, _ = expand_split(df_test)
    n_show = min(16, len(paths))
    idxs = np.random.RandomState(seed).choice(len(paths), n_show, replace=False)
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for ax, i in zip(axes.flat, idxs):
        img = Image.open(paths[i]).convert("RGB").resize((img_size, img_size))
        # test_loader uses shuffle=False and was built from df_test in the same order, so indices align
        true_name = classes[test_labels[i]]
        pred_name = classes[test_preds[i]]
        ax.imshow(img)
        ax.set_title(f"GT:{true_name} Pred:{pred_name}", color="green" if true_name == pred_name else "red", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[n_show:]:
        ax.axis("off")
    fig.suptitle(f"GT vs prediction on test set - {model_name}")
    fig.tight_layout()
    figures_dir = artifact_dir() / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = figures_dir / "test_overlays.png"
    fig.savefig(overlay_path, dpi=150)
    plt.close(fig)
    mlflow.end_run()
    print(f"Run '{run_name}' finished. All outputs are inside this mlflow run's artifacts (weights/, figures/, reports/)")




#%% 10) Five-fold cross-validation (patient-wise stratified; set use_cv=True to enable)


if use_cv:
    cv_patients_df = make_cv_splits(patients_df)
    fold_metrics = []
    all_cm = np.zeros((num_classes, num_classes))
    run_name = (f"{model_name}{'_3class' if use_3class else ''}_{weight_mode}_"
                f"cv{n_folds}_{datetime.now():%Y%m%d_%H%M%S}")
    with mlflow.start_run(run_name=run_name):
        figures_dir = artifact_dir() / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        mlflow.log_params({**all_params, "params_M": round(n_params, 1)})
        for fold in range(n_folds):
            train_df = cv_patients_df[cv_patients_df["cv_fold"] != fold]
            val_df = cv_patients_df[cv_patients_df["cv_fold"] == fold]
            train_loader, _ = make_loader(train_df, train=True, batch_size=batch_size)
            val_loader, _ = make_loader(val_df, train=False, batch_size=batch_size)
            fold_model = timm.create_model(
                model_name, pretrained=pretrained, num_classes=num_classes, img_size=img_size)
            fold_model = train_for_epochs(fold_model, train_loader, epochs)
            labels, preds = evaluate(fold_model, val_loader)
            m = compute_metrics(labels, preds)
            fold_metrics.append(m)
            all_cm += confusion_matrix(labels, preds)
            mlflow.log_metrics({f"fold{fold + 1}_{k}": v for k, v in m.items()})
            print(f"Fold {fold + 1}/{n_folds} | val acc {m['accuracy']:.4f} "
                  f"macro-F1 {m['f1_macro']:.4f}")
            del fold_model

        for k in fold_metrics[0]:
            values = [m[k] for m in fold_metrics]
            mean_v, std_v = float(np.mean(values)), float(np.std(values))
            median_v = float(np.median(values))
            lo, hi = float(np.min(values)), float(np.max(values))
            mlflow.log_metrics({f"cv_{k}_mean": mean_v, f"cv_{k}_std": std_v,
                                f"cv_{k}_median": median_v, f"cv_{k}_min": lo,
                                f"cv_{k}_max": hi})
            print(f"CV {k}: {mean_v:.4f} ± {std_v:.4f} | median {median_v:.4f} "
                  f"(range {lo:.4f}-{hi:.4f})")

        # CV plots: averaged (row-normalized) confusion matrix + per-fold metric bars
        cm_avg = all_cm / all_cm.sum(axis=1, keepdims=True) * 100
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm_avg, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(num_classes), classes, rotation=45, ha="right")
        ax.set_yticks(range(num_classes), classes)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Average confusion matrix over {n_folds} folds (%) - {model_name}")
        for i in range(num_classes):
            for j in range(num_classes):
                ax.text(j, i, f"{cm_avg[i, j]:.1f}", ha="center", va="center",
                        color="white" if cm_avg[i, j] > 50 else "black")
        fig.colorbar(im)
        fig.tight_layout()
        cm_avg_path = figures_dir / "cv_confusion_matrix_avg.png"
        fig.savefig(cm_avg_path, dpi=200)
        plt.close(fig)

        metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_micro"]
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(n_folds)
        width = 0.16
        for mi, name in enumerate(metric_names):
            vals = [m[name] for m in fold_metrics]
            ax.bar(x + (mi - (len(metric_names) - 1) / 2) * width, vals, width, label=name)
            mean_v = float(np.mean(vals))
            ax.hlines(mean_v, -0.5, n_folds - 0.5, linestyles="dashed", colors=f"C{mi}", alpha=0.6)
        ax.set_xticks(x, [f"fold {f+1}" for f in range(n_folds)])
        ax.set_ylabel("value"); ax.set_ylim(0, 1.05)
        ax.set_title(f"Per-fold metrics with mean (dashed) - {model_name}")
        ax.legend(ncol=5, fontsize=8)
        fig.tight_layout()
        folds_path = figures_dir / "cv_fold_metrics.png"
        fig.savefig(folds_path, dpi=200)
        plt.close(fig)

        print(f"CV plots saved inside this mlflow run's artifacts/figures/")


