"""
================================================================================
Fitzpatrick17k-C (Full 11,098 Cleaned Images from Zenodo 11101338 + 12739457)
3-Class Baseline Reproduction & Algorithmic Bias Analysis
Models: ResNet-18 & VGG-16
Target: 3 Classes (`benign`, `malignant`, `non-neoplastic`)
Sensitive Attribute: `fitzpatrick` (Skin Types I–VI; Light I–III vs Dark IV–VI)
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
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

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
# 2. Download Full 16,577-Image Archive (Zenodo 11101338) & Fitzpatrick17k-C.csv
# ------------------------------------------------------------------------------
DATA_DIR = "fitzpatrick17k_c_data"
EXTRACT_DIR = os.path.join(DATA_DIR, "full_17k")
os.makedirs(EXTRACT_DIR, exist_ok=True)

CSV_URL = "https://zenodo.org/api/records/12739457/files/Fitzpatrick17k-C.csv/content"
CSV_PATH = os.path.join(DATA_DIR, "Fitzpatrick17k-C.csv")
if not os.path.exists(CSV_PATH):
    print("Downloading Fitzpatrick17k-C.csv (Zenodo 12739457)...")
    urllib.request.urlretrieve(CSV_URL, CSV_PATH)

ZIP_URL = "https://zenodo.org/records/11101338/files/Fitzpatrick17k_CategorizedAbbrvs.zip?download=1"
ZIP_PATH = os.path.join(DATA_DIR, "Fitzpatrick17k_CategorizedAbbrvs.zip")
if not os.path.exists(ZIP_PATH):
    print("Downloading Fitzpatrick17k_CategorizedAbbrvs.zip (all 16,577 images from Zenodo 11101338)...")
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)

# Extract if not already extracted
if len(os.listdir(EXTRACT_DIR)) == 0:
    print("Extracting Fitzpatrick17k_CategorizedAbbrvs.zip...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print("Extraction complete.")

# ------------------------------------------------------------------------------
# 3. Index All Extracted Images & Match Against Fitzpatrick17k-C.csv
# ------------------------------------------------------------------------------
img_lookup = {}
total_files = 0
for root, _, filenames in os.walk(EXTRACT_DIR):
    for fn in filenames:
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            full_p = os.path.join(root, fn)
            img_lookup[fn] = full_p
            img_lookup[os.path.splitext(fn)[0]] = full_p
            total_files += 1
print(f"Indexed {total_files} image files in {EXTRACT_DIR}")

df = pd.read_csv(CSV_PATH)
print(f"Loaded Fitzpatrick17k-C.csv: total rows = {len(df)}")

CLASSES_3 = ["benign", "malignant", "non-neoplastic"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES_3)}

df["fitzpatrick"] = pd.to_numeric(df["fitzpatrick"], errors="coerce")
df = df[df["fitzpatrick"].isin([1, 2, 3, 4, 5, 6])].copy()
df["fitzpatrick_scale"] = df["fitzpatrick"].astype(int)

df["three_partition_label"] = df["three_partition_label"].astype(str).str.strip().str.lower()
df = df[df["three_partition_label"].isin(CLASSES_3)].copy()
df["target"] = df["three_partition_label"].map(CLASS_TO_IDX)

def resolve_image(row):
    for col in ["new_img_name", "filename", "filepath", "orig_img_name"]:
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

df["partition"] = df["partition"].astype(str).str.lower().str.strip()
train_df = df[df["partition"] == "train"].copy()
val_df   = df[df["partition"].isin(["val", "validation"])].copy()
test_df  = df[df["partition"] == "test"].copy()

print(f"\n=== Final Resolved Full Fitzpatrick17k-C Dataset ===")
print(f"Total usable images: {len(df)} | Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
print("Test Class Counts:", test_df["three_partition_label"].value_counts().to_dict())
print("Test Skin Type Counts:", test_df["fitzpatrick_scale"].value_counts().sort_index().to_dict())

# ------------------------------------------------------------------------------
# 4. PyTorch Dataset & DataLoaders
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
        return image, int(row["target"]), int(row["fitzpatrick_scale"]), str(row["md5hash"])

train_loader = DataLoader(Fitzpatrick3ClassDataset(train_df, IMAGE_TRANSFORM), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(Fitzpatrick3ClassDataset(val_df,   IMAGE_TRANSFORM), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(Fitzpatrick3ClassDataset(test_df,  IMAGE_TRANSFORM), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

# ------------------------------------------------------------------------------
# 5. Model Builders (3-Class ResNet-18 & 3-Class VGG-16)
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
# 6. Training Function (10 Epochs, Adam lr=1e-4, CrossEntropyLoss)
# ------------------------------------------------------------------------------
def train_3class_model(model, model_name, save_path, epochs=10, lr=1e-4):
    print(f"\n========== Training {model_name} (3 Classes) ==========")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_acc = 0.0
    history = []

    for epoch in range(epochs):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels, _, _ in train_loader:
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
            for imgs, labels, _, _ in val_loader:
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
# 7. Fairness & TPR Evaluation by Fitzpatrick Skin Type (1–6 & Light vs Dark)
# ------------------------------------------------------------------------------
def evaluate_3class_fairness(model, model_name):
    model.eval()
    all_probs, all_preds, all_labels, all_skins, all_ids = [], [], [], [], []
    with torch.no_grad():
        for imgs, labels, skins, ids in test_loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_skins.extend(skins.numpy().tolist())
            all_ids.extend(list(ids))

    all_probs = np.vstack(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_skins = np.array(all_skins)

    def compute_group_metrics(mask):
        y_t = all_labels[mask]
        y_p = all_preds[mask]
        p_m = all_probs[mask]
        per_class_tpr = {}
        for idx, cname in enumerate(CLASSES_3):
            pos = y_t == idx
            per_class_tpr[cname] = float((y_p[pos] == idx).mean()) if pos.sum() > 0 else None

        y_mal = (y_t == 1).astype(int)
        mal_auc = float(roc_auc_score(y_mal, p_m[:, 1])) if len(np.unique(y_mal)) == 2 else None
        valid_tprs = [v for v in per_class_tpr.values() if v is not None]
        return {
            "n": int(mask.sum()),
            "overall_acc": float((y_p == y_t).mean()),
            "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
            "macro_tpr": float(np.mean(valid_tprs)) if valid_tprs else None,
            "malignant_ovr_auc": mal_auc,
            "per_class_tpr": per_class_tpr,
            "confusion_matrix": confusion_matrix(y_t, y_p, labels=[0, 1, 2]).tolist(),
        }

    results = {
        "overall": compute_group_metrics(np.ones(len(all_labels), dtype=bool)),
        "by_skin_type": {str(s): compute_group_metrics(all_skins == s) for s in [1, 2, 3, 4, 5, 6]},
        "Light_I_III": compute_group_metrics(all_skins <= 3),
        "Dark_IV_VI": compute_group_metrics(all_skins >= 4),
    }

    light_mal_tpr = results["Light_I_III"]["per_class_tpr"]["malignant"]
    dark_mal_tpr = results["Dark_IV_VI"]["per_class_tpr"]["malignant"]
    print(f"\n--- {model_name} Test Fairness Summary ---")
    print(f"Overall Acc: {results['overall']['overall_acc']:.4f} | Macro-F1: {results['overall']['macro_f1']:.4f}")
    print(f"Malignant TPR -> Light (I-III): {light_mal_tpr:.4f} | Dark (IV-VI): {dark_mal_tpr:.4f} | Gap: {light_mal_tpr - dark_mal_tpr:+.4f}")

    pred_df = pd.DataFrame({
        "md5hash": all_ids,
        "fitzpatrick_scale": all_skins,
        "true_label": [CLASSES_3[i] for i in all_labels],
        "pred_label": [CLASSES_3[i] for i in all_preds],
        "prob_benign": all_probs[:, 0],
        "prob_malignant": all_probs[:, 1],
        "prob_non_neoplastic": all_probs[:, 2],
    })
    return results, pred_df

# ------------------------------------------------------------------------------
# 8. Run Both Models & Save Everything
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    resnet_model = build_resnet18_3class()
    resnet_hist = train_3class_model(resnet_model, "ResNet18_3Class", "fitzc_full_resnet18_3class.pth")
    resnet_res, resnet_preds = evaluate_3class_fairness(resnet_model, "ResNet18_3Class")
    resnet_preds.to_csv("fitzc_full_resnet18_3class_predictions.csv", index=False)

    vgg_model = build_vgg16_3class()
    vgg_hist = train_3class_model(vgg_model, "VGG16_3Class", "fitzc_full_vgg16_3class.pth")
    vgg_res, vgg_preds = evaluate_3class_fairness(vgg_model, "VGG16_3Class")
    vgg_preds.to_csv("fitzc_full_vgg16_3class_predictions.csv", index=False)

    full_metrics = {
        "dataset": "Fitzpatrick17k-C Full (Zenodo 11101338 + 12739457)",
        "classes": CLASSES_3,
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "ResNet18_3Class": {"history": resnet_hist, "eval": resnet_res},
        "VGG16_3Class": {"history": vgg_hist, "eval": vgg_res},
    }
    with open("fitzpatrick17k_c_full_3class_metrics.json", "w") as f:
        json.dump(full_metrics, f, indent=2)
    print("\nAll full-dataset 3-class checkpoints, predictions, and metrics saved successfully!")
