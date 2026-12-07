"""
================================================================================
Fitzpatrick17k Full Dataset (16,012 Valid Images from 16,577-Image Archive)
3-Class Baseline Reproduction & Algorithmic Bias Analysis
Models: ResNet-18 & VGG-16
Target: 3 Classes (`benign`, `malignant`, `non-neoplastic`)
Sensitive Groups:
  - Light Skin: Fitzpatrick Types {1, 2, 3}
  - Dark Skin:  Fitzpatrick Types {4, 5, 6}
Hyperparameters: epochs=10, lr=0.0001 (Adam), batch_size=16, seed=42
================================================================================
"""

import os
import json
import zipfile
import random
import urllib.request
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# ------------------------------------------------------------------------------
# 1. Reproducibility & Hardware Setup
# ------------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ------------------------------------------------------------------------------
# 2. Load Full 16,577-Image Archive & metadata_updated.csv
# ------------------------------------------------------------------------------
DATA_DIR = "fitzpatrick17k_c_data"
EXTRACT_DIR = os.path.join(DATA_DIR, "full_17k")
os.makedirs(EXTRACT_DIR, exist_ok=True)

META_URL = "https://derm.cs.sfu.ca/critique/Fitzpatrick17k/metadata_updated.csv"
META_PATH = os.path.join(DATA_DIR, "metadata_updated.csv")
if not os.path.exists(META_PATH):
    print("Downloading metadata_updated.csv...")
    urllib.request.urlretrieve(META_URL, META_PATH)

ZIP_URL = "https://zenodo.org/records/11101338/files/Fitzpatrick17k_CategorizedAbbrvs.zip?download=1"
ZIP_PATH = os.path.join(DATA_DIR, "Fitzpatrick17k_CategorizedAbbrvs.zip")
if not os.path.exists(ZIP_PATH):
    print("Downloading Fitzpatrick17k_CategorizedAbbrvs.zip...")
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)

if len(os.listdir(EXTRACT_DIR)) == 0:
    print("Extracting Fitzpatrick17k_CategorizedAbbrvs.zip...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)

# Index all 16,577 image files on disk
img_lookup = {}
for root, _, filenames in os.walk(EXTRACT_DIR):
    for fn in filenames:
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            full_p = os.path.join(root, fn)
            img_lookup[fn] = full_p
            img_lookup[os.path.splitext(fn)[0]] = full_p

df = pd.read_csv(META_PATH)

def resolve_image(row):
    for col in ["new_img_name", "orig_img_name", "md5hash"]:
        if col in row and pd.notna(row[col]):
            base = os.path.basename(str(row[col]).strip())
            if base in img_lookup:
                return img_lookup[base]
            stem = os.path.splitext(base)[0]
            if stem in img_lookup:
                return img_lookup[stem]
    return None

df["image_path"] = df.apply(resolve_image, axis=1)
df = df[df["image_path"].notna()].copy()

# Filter to valid Fitzpatrick Skin Types 1..6 and 3 classes
CLASSES_3 = ["benign", "malignant", "non-neoplastic"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES_3)}

df["fitzpatrick"] = pd.to_numeric(df["fitzpatrick"], errors="coerce")
df = df[df["fitzpatrick"].isin([1, 2, 3, 4, 5, 6])].copy()
df["fitzpatrick_scale"] = df["fitzpatrick"].astype(int)
df["skin_group"] = np.where(df["fitzpatrick_scale"] <= 3, "Light (1-3)", "Dark (4-6)")

df["three_partition_label"] = df["three_partition_label"].astype(str).str.strip().str.lower()
df = df[df["three_partition_label"].isin(CLASSES_3)].copy()
df["target"] = df["three_partition_label"].map(CLASS_TO_IDX)

# Stratified 70% Train / 15% Val / 15% Test split across (target + skin_group)
df["strat_key"] = df["target"].astype(str) + "_" + df["skin_group"]
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=SEED, stratify=df["strat_key"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["strat_key"]
)

print(f"\n=== Full Fitzpatrick17k Dataset (16,012 Valid Images) ===")
print(f"Splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
print("Test Class Counts:", test_df["three_partition_label"].value_counts().to_dict())
print("Test Skin Group Counts:", test_df["skin_group"].value_counts().to_dict())

# ------------------------------------------------------------------------------
# 3. PyTorch Dataset & DataLoaders (batch_size = 16)
# ------------------------------------------------------------------------------
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class Fitzpatrick3ClassDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        is_dark = 1 if int(row["fitzpatrick_scale"]) >= 4 else 0
        return image, int(row["target"]), is_dark, int(row["fitzpatrick_scale"]), str(row["md5hash"])

BATCH_SIZE = 16
train_loader = DataLoader(Fitzpatrick3ClassDataset(train_df, IMAGE_TRANSFORM), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(Fitzpatrick3ClassDataset(val_df,   IMAGE_TRANSFORM), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(Fitzpatrick3ClassDataset(test_df,  IMAGE_TRANSFORM), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ------------------------------------------------------------------------------
# 4. Model Builders (3-Class ResNet-18 & 3-Class VGG-16)
# ------------------------------------------------------------------------------
def build_resnet18_3class():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 3)
    return model.to(device)

def build_vgg16_3class():
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 3)
    return model.to(device)

# ------------------------------------------------------------------------------
# 5. Training Loop (10 Epochs, lr=0.0001, batch_size=16, CrossEntropyLoss)
# ------------------------------------------------------------------------------
def train_3class_model(model, model_name, save_path, epochs=10, lr=0.0001):
    print(f"\n========== Training {model_name} (10 Epochs, lr={lr}, batch_size={BATCH_SIZE}) ==========")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_acc = 0.0
    history = []

    for epoch in range(epochs):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels, _, _, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(logits, dim=1)
            tr_correct += (preds == labels).sum().item()
            tr_total += imgs.size(0)

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels, _, _, _ in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                va_loss += loss.item() * imgs.size(0)
                preds = torch.argmax(logits, dim=1)
                va_correct += (preds == labels).sum().item()
                va_total += imgs.size(0)

        tr_acc, va_acc = tr_correct / tr_total, va_correct / va_total
        history.append({
            "epoch": epoch + 1,
            "train_loss": tr_loss / tr_total,
            "train_acc": tr_acc,
            "val_loss": va_loss / va_total,
            "val_acc": va_acc,
        })
        print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {tr_loss/tr_total:.4f} Acc: {tr_acc:.4f} | Val Loss: {va_loss/va_total:.4f} Acc: {va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    print(f"Best {model_name} Val Acc: {best_val_acc:.4f} -> Saved to {save_path}")
    return history

# ------------------------------------------------------------------------------
# 6. Evaluation: Accuracy, Weighted Precision/Recall/F1, AUROC, TPRs & EO Gap
# ------------------------------------------------------------------------------
def evaluate_model(model, model_name):
    model.eval()
    all_probs, all_preds, all_labels, all_dark, all_skins, all_ids = [], [], [], [], [], []
    with torch.no_grad():
        for imgs, labels, is_dark, skins, ids in test_loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_dark.extend(is_dark.numpy().tolist())
            all_skins.extend(skins.numpy().tolist())
            all_ids.extend(list(ids))

    all_probs = np.vstack(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_dark = np.array(all_dark)
    all_skins = np.array(all_skins)

    def compute_metrics(mask):
        y_t = all_labels[mask]
        y_p = all_preds[mask]
        p_m = all_probs[mask]

        acc = float(accuracy_score(y_t, y_p))
        w_prec = float(precision_score(y_t, y_p, average="weighted", zero_division=0))
        w_rec = float(recall_score(y_t, y_p, average="weighted", zero_division=0))
        w_f1 = float(f1_score(y_t, y_p, average="weighted", zero_division=0))
        m_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))

        auroc_ovr_weighted = float(roc_auc_score(y_t, p_m, multi_class="ovr", average="weighted"))
        auroc_ovr_macro = float(roc_auc_score(y_t, p_m, multi_class="ovr", average="macro"))

        per_class_tpr = {}
        per_class_auroc = {}
        roc_curves = {}
        for idx, cname in enumerate(CLASSES_3):
            pos = y_t == idx
            per_class_tpr[cname] = float((y_p[pos] == idx).mean()) if pos.sum() > 0 else None
            y_bin = (y_t == idx).astype(int)
            per_class_auroc[cname] = float(roc_auc_score(y_bin, p_m[:, idx]))
            fpr_arr, tpr_arr, _ = roc_curve(y_bin, p_m[:, idx])
            # Downsample ROC curve to <= 60 points for compact JSON storage
            step = max(1, len(fpr_arr) // 60)
            roc_curves[cname] = {
                "fpr": [round(float(x), 4) for x in fpr_arr[::step]] + [1.0],
                "tpr": [round(float(x), 4) for x in tpr_arr[::step]] + [1.0],
            }

        macro_tpr = float(np.mean(list(per_class_tpr.values())))
        return {
            "n": int(mask.sum()),
            "accuracy": acc,
            "weighted_precision": w_prec,
            "weighted_recall": w_rec,
            "weighted_f1": w_f1,
            "macro_f1": m_f1,
            "macro_tpr": macro_tpr,
            "auroc_ovr_weighted": auroc_ovr_weighted,
            "auroc_ovr_macro": auroc_ovr_macro,
            "per_class_tpr": per_class_tpr,
            "per_class_auroc": per_class_auroc,
            "roc_curves": roc_curves,
            "confusion_matrix": confusion_matrix(y_t, y_p, labels=[0, 1, 2]).tolist(),
        }

    overall_m = compute_metrics(np.ones(len(all_labels), dtype=bool))
    light_m   = compute_metrics(all_dark == 0)  # Skin types 1, 2, 3
    dark_m    = compute_metrics(all_dark == 1)  # Skin types 4, 5, 6

    eo_gap = {
        cname: light_m["per_class_tpr"][cname] - dark_m["per_class_tpr"][cname]
        for cname in CLASSES_3
    }
    eo_gap["macro_tpr"] = light_m["macro_tpr"] - dark_m["macro_tpr"]

    print(f"\n--- {model_name} Test Summary (n={overall_m['n']}) ---")
    print(f"Overall -> Acc: {overall_m['accuracy']:.4f} | W-Prec: {overall_m['weighted_precision']:.4f} | W-Rec: {overall_m['weighted_recall']:.4f} | W-F1: {overall_m['weighted_f1']:.4f} | AUROC(W): {overall_m['auroc_ovr_weighted']:.4f}")
    print(f"Light (1,2,3) -> Acc: {light_m['accuracy']:.4f} | Malignant TPR: {light_m['per_class_tpr']['malignant']:.4f} | Benign TPR: {light_m['per_class_tpr']['benign']:.4f} | Non-Neo TPR: {light_m['per_class_tpr']['non-neoplastic']:.4f}")
    print(f"Dark  (4,5,6) -> Acc: {dark_m['accuracy']:.4f} | Malignant TPR: {dark_m['per_class_tpr']['malignant']:.4f} | Benign TPR: {dark_m['per_class_tpr']['benign']:.4f} | Non-Neo TPR: {dark_m['per_class_tpr']['non-neoplastic']:.4f}")
    print(f"Equal Opportunity Gap (Light - Dark) -> Malignant: {eo_gap['malignant']:+.4f} | Benign: {eo_gap['benign']:+.4f} | Non-Neo: {eo_gap['non-neoplastic']:+.4f} | Macro-TPR: {eo_gap['macro_tpr']:+.4f}")

    pred_df = pd.DataFrame({
        "md5hash": all_ids,
        "fitzpatrick_scale": all_skins,
        "skin_group": ["Dark (4-6)" if d == 1 else "Light (1-3)" for d in all_dark],
        "true_label": [CLASSES_3[i] for i in all_labels],
        "pred_label": [CLASSES_3[i] for i in all_preds],
        "prob_benign": all_probs[:, 0],
        "prob_malignant": all_probs[:, 1],
        "prob_non_neoplastic": all_probs[:, 2],
    })

    return {
        "overall": overall_m,
        "Light_1_2_3": light_m,
        "Dark_4_5_6": dark_m,
        "equal_opportunity_gap": eo_gap,
    }, pred_df

# ------------------------------------------------------------------------------
# 7. Run Both Models & Save Everything
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    resnet_model = build_resnet18_3class()
    resnet_hist = train_3class_model(resnet_model, "ResNet18_3Class", "fitz16k_resnet18_3class.pth")
    resnet_eval, resnet_preds = evaluate_model(resnet_model, "ResNet18_3Class")
    resnet_preds.to_csv("fitz16k_resnet18_3class_predictions.csv", index=False)

    vgg_model = build_vgg16_3class()
    vgg_hist = train_3class_model(vgg_model, "VGG16_3Class", "fitz16k_vgg16_3class.pth")
    vgg_eval, vgg_preds = evaluate_model(vgg_model, "VGG16_3Class")
    vgg_preds.to_csv("fitz16k_vgg16_3class_predictions.csv", index=False)

    full_metrics = {
        "dataset": "Fitzpatrick17k Full (16,012 valid images from 16,577-image archive)",
        "classes": CLASSES_3,
        "hyperparameters": {"epochs": 10, "lr": 0.0001, "batch_size": 16, "optimizer": "Adam", "seed": 42},
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "ResNet18_3Class": {"history": resnet_hist, "eval": resnet_eval},
        "VGG16_3Class": {"history": vgg_hist, "eval": vgg_eval},
    }
    with open("fitz16k_3class_metrics.json", "w") as f:
        json.dump(full_metrics, f, indent=2)
    print("\nAll full-16k 3-class checkpoints, predictions, and metrics saved!")

