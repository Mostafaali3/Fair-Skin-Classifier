"""
Generates 5 high-resolution (300 DPI) comparative plots for ResNet-18 vs. VGG-16
from `results/fitz16k_3class_metrics.json` into `assets/figures/`.
"""

import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [REPO_ROOT / "assets" / "figures"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

with open(REPO_ROOT / "results" / "fitz16k_3class_metrics.json", "r", encoding="utf-8") as f:
    DATA = json.load(f)


def get_font(size, bold=False):
    candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/seguisb.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def save_all(img, fname):
    final_img = img.resize((img.width // 2, img.height // 2), Image.Resampling.LANCZOS)
    for d in OUT_DIRS:
        final_img.save(d / fname, dpi=(300, 300))
    print(f"Saved {fname}")


def draw_text_centered(draw, x, y, text, font, fill=(30, 35, 45)):
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x - w / 2, y - h / 2), text, font=font, fill=fill)

C_RES = (214, 39, 40)     # ResNet-18 Crimson
C_VGG = (31, 119, 180)    # VGG-16 Steel Blue
C_LIGHT = (44, 160, 44)   # Light Skin (1,2,3) Green
C_DARK = (148, 103, 189)  # Dark Skin (4,5,6) Purple
C_NEO = (255, 127, 14)    # Orange
C_GRID = (225, 230, 236)
C_TEXT = (30, 35, 45)
C_MUTED = (100, 110, 125)

# ==============================================================================
# Plot 1: 3-Class TPRs (Light 1-3 vs Dark 4-6) & Equal Opportunity Gap
# ==============================================================================
def plot_tpr_and_eo_gap():
    W, H = 2600, 1280
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(25, True)
    f_tick = get_font(22, False)
    f_val = get_font(22, True)

    draw_text_centered(draw, W // 2, 50, "Full Fitzpatrick17k (16,012 Images): TPR & Equal Opportunity Gap (Light 1-3 vs. Dark 4-6)", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Test Split (n=2,402: Light [1,2,3]=1,659 | Dark [4,5,6]=743) | 10 Epochs, lr=0.0001, batch_size=16", f_sub, C_MUTED)

    # Panel A: ResNet-18 vs VGG-16 Light vs Dark for Benign, Malignant, Non-Neo
    x0, x1, y0, y1 = 130, 1420, 215, 1020
    draw_text_centered(draw, (x0 + x1) // 2, 145, "A. Per-Class TPR: Light (1,2,3) vs. Dark (4,5,6)", f_ax, C_TEXT)
    draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = y1 - (pct / 100.0) * (y1 - y0)
        draw.line([x0, yy, x1, yy], fill=C_GRID, width=2)
        draw.text((x0 - 68, yy - 12), f"{pct}%", font=f_tick, fill=C_MUTED)

    groups = [
        ("ResNet-18\nMalignant", DATA["ResNet18_3Class"]["eval"]["Light_1_2_3"]["per_class_tpr"]["malignant"]*100, DATA["ResNet18_3Class"]["eval"]["Dark_4_5_6"]["per_class_tpr"]["malignant"]*100),
        ("VGG-16\nMalignant",    DATA["VGG16_3Class"]["eval"]["Light_1_2_3"]["per_class_tpr"]["malignant"]*100,    DATA["VGG16_3Class"]["eval"]["Dark_4_5_6"]["per_class_tpr"]["malignant"]*100),
        ("ResNet-18\nBenign",    DATA["ResNet18_3Class"]["eval"]["Light_1_2_3"]["per_class_tpr"]["benign"]*100,    DATA["ResNet18_3Class"]["eval"]["Dark_4_5_6"]["per_class_tpr"]["benign"]*100),
        ("VGG-16\nBenign",       DATA["VGG16_3Class"]["eval"]["Light_1_2_3"]["per_class_tpr"]["benign"]*100,       DATA["VGG16_3Class"]["eval"]["Dark_4_5_6"]["per_class_tpr"]["benign"]*100),
        ("ResNet-18\nNon-Neo",   DATA["ResNet18_3Class"]["eval"]["Light_1_2_3"]["per_class_tpr"]["non-neoplastic"]*100, DATA["ResNet18_3Class"]["eval"]["Dark_4_5_6"]["per_class_tpr"]["non-neoplastic"]*100),
        ("VGG-16\nNon-Neo",      DATA["VGG16_3Class"]["eval"]["Light_1_2_3"]["per_class_tpr"]["non-neoplastic"]*100,    DATA["VGG16_3Class"]["eval"]["Dark_4_5_6"]["per_class_tpr"]["non-neoplastic"]*100),
    ]
    grp_w = (x1 - x0) / 6.0
    bw = grp_w * 0.30
    for i, (lbl, vl, vd) in enumerate(groups):
        cx = x0 + (i + 0.5) * grp_w
        by0 = y1 - (vl / 100.0) * (y1 - y0)
        draw.rectangle([cx - bw - 4, by0, cx - 4, y1], fill=C_LIGHT, outline=(40, 40, 40), width=2)
        draw_text_centered(draw, cx - bw/2 - 4, by0 - 18, f"{vl:.1f}%", f_val, C_LIGHT)
        dy0 = y1 - (vd / 100.0) * (y1 - y0)
        draw.rectangle([cx + 4, dy0, cx + bw + 4, y1], fill=C_DARK, outline=(40, 40, 40), width=2)
        draw_text_centered(draw, cx + bw/2 + 4, dy0 - 18, f"{vd:.1f}%", f_val, C_DARK)
        draw_text_centered(draw, cx, y1 + 38, lbl, f_tick, C_TEXT)

    # Panel B: Equal Opportunity Gap (Light - Dark)
    bx0, bx1 = 1560, 2470
    draw_text_centered(draw, (bx0 + bx1) // 2, 145, "B. Equal Opportunity Gap (TPR Light - TPR Dark)", f_ax, C_TEXT)
    draw.rectangle([bx0, y0, bx1, y1], outline=(50, 55, 65), width=3)
    min_g, max_g = -8.0, 10.0
    for g in [-6, -4, -2, 0, 2, 4, 6, 8]:
        yy = y1 - ((g - min_g) / (max_g - min_g)) * (y1 - y0)
        draw.line([bx0, yy, bx1, yy], fill=(90, 95, 105) if g == 0 else C_GRID, width=3 if g == 0 else 2)
        draw.text((bx0 - 68, yy - 12), f"{g:+}%", font=f_tick, fill=C_MUTED)
    y_zero = y1 - ((0 - min_g) / (max_g - min_g)) * (y1 - y0)

    eo_cats = [("Malignant\nEO Gap", "malignant"), ("Benign\nEO Gap", "benign"), ("Non-Neo\nEO Gap", "non-neoplastic"), ("Macro-TPR\nEO Gap", "macro_tpr")]
    eg_w = (bx1 - bx0) / 4.0
    ebw = eg_w * 0.30
    for i, (clbl, ckey) in enumerate(eo_cats):
        cx = bx0 + (i + 0.5) * eg_w
        vr = DATA["ResNet18_3Class"]["eval"]["equal_opportunity_gap"][ckey] * 100
        vv = DATA["VGG16_3Class"]["eval"]["equal_opportunity_gap"][ckey] * 100
        for val, col, ox in [(vr, C_RES, -ebw - 5), (vv, C_VGG, 5)]:
            y_val = y1 - ((val - min_g) / (max_g - min_g)) * (y1 - y0)
            top, bot = min(y_zero, y_val), max(y_zero, y_val)
            draw.rectangle([cx + ox, top, cx + ox + ebw, bot], fill=col, outline=(40, 40, 40), width=2)
            ty = top - 20 if val >= 0 else bot + 20
            draw_text_centered(draw, cx + ox + ebw / 2, ty, f"{val:+.1f}%", f_val, col)
        draw_text_centered(draw, cx, y1 + 38, clbl, f_tick, C_TEXT)

    # Legend
    draw.rectangle([380, 1140, 2220, 1220], fill=(248, 249, 251), outline=(200, 205, 215), width=2)
    items = [(C_LIGHT, "Light Skin (1,2,3)"), (C_DARK, "Dark Skin (4,5,6)"), (C_RES, "ResNet-18 (3-Class)"), (C_VGG, "VGG-16 (3-Class)")]
    lx = 430
    for col, txt in items:
        draw.rectangle([lx, 1165, lx + 40, 1195], fill=col)
        draw.text((lx + 52, 1165), txt, font=f_ax, fill=C_TEXT)
        lx += 430
    save_all(img, "fitz16k_tpr_and_eo_gap.png")

# ==============================================================================
# Plot 2: Accuracy, Weighted Precision, Recall, F1, & AUROC Comparison
# ==============================================================================
def plot_metrics_comparison():
    W, H = 2550, 1200
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(25, True)
    f_tick = get_font(21, False)
    f_val = get_font(20, True)

    draw_text_centered(draw, W // 2, 50, "ResNet-18 vs. VGG-16 Performance & AUROC: Overall, Light (1-3), and Dark (4-6)", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, and Weighted OvR AUROC", f_sub, C_MUTED)

    metrics = [
        ("Accuracy", "accuracy"),
        ("Weighted\nPrecision", "weighted_precision"),
        ("Weighted\nRecall", "weighted_recall"),
        ("Weighted\nF1-Score", "weighted_f1"),
        ("Weighted\nAUROC", "auroc_ovr_weighted"),
    ]

    for title, gkey, x0, x1 in [
        ("A. Overall Test Set (n=2,402)", "overall", 120, 860),
        ("B. Light Skin Types 1,2,3 (n=1,659)", "Light_1_2_3", 950, 1690),
        ("C. Dark Skin Types 4,5,6 (n=743)", "Dark_4_5_6", 1780, 2520),
    ]:
        y0, y1 = 190, 980
        draw_text_centered(draw, (x0 + x1) // 2, 145, title, f_ax, C_TEXT)
        draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
        for pct in [50, 60, 70, 80, 90, 100]:
            yy = y1 - ((pct - 50) / 50.0) * (y1 - y0)
            draw.line([x0, yy, x1, yy], fill=C_GRID, width=2)
            draw.text((x0 - 65, yy - 12), f"{pct}%", font=f_tick, fill=C_MUTED)

        gw = (x1 - x0) / 5.0
        bw = gw * 0.32
        for i, (mlbl, mkey) in enumerate(metrics):
            cx = x0 + (i + 0.5) * gw
            vr = DATA["ResNet18_3Class"]["eval"][gkey][mkey] * 100
            vv = DATA["VGG16_3Class"]["eval"][gkey][mkey] * 100
            ry0 = y1 - ((vr - 50) / 50.0) * (y1 - y0)
            vy0 = y1 - ((vv - 50) / 50.0) * (y1 - y0)
            draw.rectangle([cx - bw - 3, ry0, cx - 3, y1], fill=C_RES, outline=(40, 40, 40), width=2)
            draw_text_centered(draw, cx - bw/2 - 3, ry0 - 18, f"{vr:.1f}", f_val, C_RES)
            draw.rectangle([cx + 3, vy0, cx + bw + 3, y1], fill=C_VGG, outline=(40, 40, 40), width=2)
            draw_text_centered(draw, cx + bw/2 + 3, vy0 - 18, f"{vv:.1f}", f_val, C_VGG)
            draw_text_centered(draw, cx, y1 + 36, mlbl, f_tick, C_TEXT)

    draw.rectangle([780, 1085, 1770, 1160], fill=(248, 249, 251), outline=(200, 205, 215), width=2)
    draw.rectangle([820, 1107, 865, 1137], fill=C_RES)
    draw.text((880, 1107), "ResNet-18 (3-Class)", font=f_ax, fill=C_TEXT)
    draw.rectangle([1300, 1107, 1345, 1137], fill=C_VGG)
    draw.text((1360, 1107), "VGG-16 (3-Class)", font=f_ax, fill=C_TEXT)
    save_all(img, "fitz16k_metrics_comparison.png")

# ==============================================================================
# Plot 3: One-vs-Rest ROC Curves (Light 1-3 vs Dark 4-6) for ResNet-18 & VGG-16
# ==============================================================================
def plot_roc_curves():
    W, H = 2500, 1220
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(25, True)
    f_tick = get_font(21, False)

    draw_text_centered(draw, W // 2, 50, "One-vs-Rest ROC Curves: Light (1,2,3) vs. Dark (4,5,6) Skin", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Solid = Light Skin (1,2,3) | Dashed = Dark Skin (4,5,6) | Comparing ResNet-18 vs. VGG-16", f_sub, C_MUTED)

    class_cols = [("malignant", (214, 39, 40)), ("benign", (44, 160, 44)), ("non-neoplastic", (31, 119, 180))]
    for mtitle, mkey, x0, x1 in [
        ("A. ResNet-18 (Overall Weighted AUROC = 0.8523)", "ResNet18_3Class", 150, 1160),
        ("B. VGG-16 (Overall Weighted AUROC = 0.8015)", "VGG16_3Class", 1360, 2370),
    ]:
        y0, y1 = 185, 985
        draw_text_centered(draw, (x0 + x1) // 2, 145, mtitle, f_ax, C_TEXT)
        draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
        for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            yy = y1 - t * (y1 - y0)
            xx = x0 + t * (x1 - x0)
            draw.line([x0, yy, x1, yy], fill=C_GRID, width=2)
            draw.line([xx, y0, xx, y1], fill=C_GRID, width=2)
            draw.text((x0 - 55, yy - 12), f"{t:.1f}", font=f_tick, fill=C_MUTED)
            draw_text_centered(draw, xx, y1 + 26, f"{t:.1f}", f_tick, C_MUTED)
        draw.line([x0, y1, x1, y0], fill=(170, 175, 185), width=2)

        ly = y1 - 240
        for cname, col in class_cols:
            for gkey, glbl, is_dash in [("Light_1_2_3", "Light(1-3)", False), ("Dark_4_5_6", "Dark(4-6)", True)]:
                rc = DATA[mkey]["eval"][gkey]["roc_curves"][cname]
                auc_v = DATA[mkey]["eval"][gkey]["per_class_auroc"][cname]
                pts = [(x0 + fx * (x1 - x0), y1 - ty * (y1 - y0)) for fx, ty in zip(rc["fpr"], rc["tpr"])]
                for i in range(len(pts) - 1):
                    if not is_dash or i % 2 == 0:
                        draw.line([pts[i], pts[i+1]], fill=col, width=4 if not is_dash else 3)
                draw.text((x1 - 375, ly), f"{cname[:7]} {glbl}: {auc_v:.3f}", font=f_tick, fill=col)
                ly += 34

    draw_text_centered(draw, 655, 1050, "False Positive Rate (FPR)", f_ax, C_TEXT)
    draw_text_centered(draw, 1865, 1050, "False Positive Rate (FPR)", f_ax, C_TEXT)
    save_all(img, "fitz16k_roc_curves.png")

# ==============================================================================
# Plot 4: Normalized Confusion Matrices (Light 1-3 vs Dark 4-6)
# ==============================================================================
def plot_confusion_matrices():
    W, H = 2400, 1880
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_ax = get_font(28, True)
    f_cell = get_font(26, True)
    f_tick = get_font(22, False)

    draw_text_centered(draw, W // 2, 50, "Normalized Confusion Matrices (Full 16,012 Images): Light (1-3) vs. Dark (4-6)", f_title, C_TEXT)
    labels = ["Benign", "Malignant", "Non-Neo"]

    grid = [
        ("ResNet-18 — Light Skin (1,2,3 | n=1,659)", "ResNet18_3Class", "Light_1_2_3", 260, 190),
        ("ResNet-18 — Dark Skin (4,5,6 | n=743)",   "ResNet18_3Class", "Dark_4_5_6",  1360, 190),
        ("VGG-16 — Light Skin (1,2,3 | n=1,659)",    "VGG16_3Class",    "Light_1_2_3", 260, 1060),
        ("VGG-16 — Dark Skin (4,5,6 | n=743)",      "VGG16_3Class",    "Dark_4_5_6",  1360, 1060),
    ]
    cw = 240
    for title, mkey, gkey, x0, y0 in grid:
        draw_text_centered(draw, x0 + 1.5 * cw, y0 - 45, title, f_ax, C_TEXT)
        cm = DATA[mkey]["eval"][gkey]["confusion_matrix"]
        for i in range(3):
            row_sum = sum(cm[i])
            draw.text((x0 - 120, y0 + (i + 0.42) * cw), labels[i], font=f_tick, fill=C_TEXT)
            for j in range(3):
                if i == 0:
                    draw_text_centered(draw, x0 + (j + 0.5) * cw, y0 + 3 * cw + 30, f"Pred: {labels[j]}", f_tick, C_TEXT)
                cnt = cm[i][j]
                pct = (cnt / row_sum * 100.0) if row_sum > 0 else 0.0
                intensity = pct / 100.0
                fill_c = (int(245 - 200 * intensity), int(248 - 140 * intensity), int(252 - 60 * intensity))
                t_col = (255, 255, 255) if intensity > 0.55 else C_TEXT
                rx0, ry0 = x0 + j * cw, y0 + i * cw
                draw.rectangle([rx0, ry0, rx0 + cw, ry0 + cw], fill=fill_c, outline=(255, 255, 255), width=4)
                draw_text_centered(draw, rx0 + cw / 2, ry0 + cw / 2 - 14, f"{pct:.1f}%", f_cell, t_col)
                draw_text_centered(draw, rx0 + cw / 2, ry0 + cw / 2 + 22, f"({cnt})", f_tick, t_col)
    save_all(img, "fitz16k_confusion_matrices.png")

# ==============================================================================
# Plot 5: 10-Epoch Training & Validation Curves
# ==============================================================================
def plot_training_curves():
    W, H = 2500, 1180
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(26, True)
    f_tick = get_font(22, False)

    draw_text_centered(draw, W // 2, 50, "Full 16,012-Image Training Progression (10 Epochs, lr=0.0001, batch_size=16)", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Thick = Validation | Thin = Training | Best Checkpoints: ResNet-18 (82.43% Val), VGG-16 (80.31% Val)", f_sub, C_MUTED)

    res_h = DATA["ResNet18_3Class"]["history"]
    vgg_h = DATA["VGG16_3Class"]["history"]

    for panel, x0, x1, key_tr, key_va, max_y, title in [
        ("acc", 140, 1200, "train_acc", "val_acc", 1.05, "A. Accuracy (ResNet-18 Best Val: 82.43% | VGG-16: 80.31%)"),
        ("loss", 1360, 2420, "train_loss", "val_loss", 1.2, "B. Cross-Entropy Loss (ResNet-18 vs. VGG-16)"),
    ]:
        y0, y1 = 180, 970
        draw_text_centered(draw, (x0 + x1) // 2, 142, title, f_ax, C_TEXT)
        draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
        ticks = [0.2, 0.4, 0.6, 0.8, 1.0] if panel == "acc" else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        for t in ticks:
            yy = y1 - (t / max_y) * (y1 - y0)
            draw.line([x0, yy, x1, yy], fill=C_GRID, width=2)
            lbl = f"{int(t*100)}%" if panel == "acc" else f"{t:.1f}"
            draw.text((x0 - 70, yy - 12), lbl, font=f_tick, fill=C_MUTED)

        for i in range(10):
            xx = x0 + (i / 9.0) * (x1 - x0)
            draw.line([xx, y0, xx, y1], fill=C_GRID, width=1)
            draw_text_centered(draw, xx, y1 + 28, f"Ep {i+1}", f_tick, C_TEXT)

        for hist, col in [(res_h, C_RES), (vgg_h, C_VGG)]:
            pts_tr = [(x0 + (i / 9.0) * (x1 - x0), y1 - (h[key_tr] / max_y) * (y1 - y0)) for i, h in enumerate(hist)]
            pts_va = [(x0 + (i / 9.0) * (x1 - x0), y1 - (h[key_va] / max_y) * (y1 - y0)) for i, h in enumerate(hist)]
            for i in range(9):
                draw.line([pts_tr[i], pts_tr[i+1]], fill=col, width=2)
                draw.line([pts_va[i], pts_va[i+1]], fill=col, width=5)
            for px, py in pts_va:
                draw.ellipse([px-6, py-6, px+6, py+6], fill=col)

    draw.rectangle([740, 1055, 1760, 1135], fill=(248, 249, 251), outline=(200, 205, 215), width=2)
    draw.line([780, 1095, 835, 1095], fill=C_RES, width=6)
    draw.text((850, 1080), "ResNet-18 (3-Class)", font=f_ax, fill=C_TEXT)
    draw.line([1260, 1095, 1315, 1095], fill=C_VGG, width=6)
    draw.text((1330, 1080), "VGG-16 (3-Class)", font=f_ax, fill=C_TEXT)
    save_all(img, "fitz16k_training_curves.png")

if __name__ == "__main__":
    plot_tpr_and_eo_gap()
    plot_metrics_comparison()
    plot_roc_curves()
    plot_confusion_matrices()
    plot_training_curves()
    print("All 5 full-16k comparative plots generated successfully!")

