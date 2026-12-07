"""
Generates 5 high-resolution (300 DPI) comparative plots for ResNet-18 vs. VGG-16
from `results/fitzpatrick17k_c_full_3class_metrics.json` into `assets/figures/`.
"""

import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [REPO_ROOT / "assets" / "figures"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

with open(REPO_ROOT / "results" / "fitzpatrick17k_c_full_3class_metrics.json", "r", encoding="utf-8") as f:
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

# Palette
C_RES = (214, 39, 40)     # ResNet-18 Crimson
C_VGG = (31, 119, 180)    # VGG-16 Steel Blue
C_LIGHT = (44, 160, 44)   # Light Skin Green
C_DARK = (148, 103, 189)  # Dark Skin Purple
C_GRID = (225, 230, 236)
C_TEXT = (30, 35, 45)
C_MUTED = (100, 110, 125)

# ==============================================================================
# Plot 1: Malignant TPR & Macro-TPR across Fitzpatrick Skin Types I-VI (ResNet vs VGG16)
# ==============================================================================
def plot_tpr_by_skin_type():
    W, H = 2600, 1280
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(44, True)
    f_sub = get_font(28, False)
    f_ax = get_font(26, True)
    f_tick = get_font(24, False)
    f_val = get_font(22, True)

    draw_text_centered(draw, W // 2, 52, "Fitzpatrick17k-C Full (11,098 Images, 3 Classes): ResNet-18 vs. VGG-16 TPR by Skin Type", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 100, "Evaluated on Test Split (n=2,219: Benign=289, Malignant=325, Non-Neoplastic=1,605)", f_sub, C_MUTED)

    panels = [
        ("A. Malignant True Positive Rate (Cancer Sensitivity)", "malignant", 140, 1220),
        ("B. 3-Class Macro-Average TPR (Benign + Malignant + Non-Neoplastic)", "macro_tpr", 1380, 2460),
    ]
    skins = ["1", "2", "3", "4", "5", "6"]
    skin_labels = ["Type I\n(n=456)", "Type II\n(n=739)", "Type III\n(n=430)", "Type IV\n(n=356)", "Type V\n(n=161)", "Type VI\n(n=77)"]

    for title, metric_key, x0, x1 in panels:
        y0, y1 = 185, 1040
        draw_text_centered(draw, (x0 + x1) // 2, 148, title, f_ax, C_TEXT)
        draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
        for pct in [0, 20, 40, 60, 80, 100]:
            yy = y1 - (pct / 100.0) * (y1 - y0)
            draw.line([x0, yy, x1, yy], fill=C_GRID, width=2)
            draw.text((x0 - 72, yy - 14), f"{pct}%", font=f_tick, fill=C_MUTED)

        grp_w = (x1 - x0) / 6.0
        bar_w = grp_w * 0.32
        for i, s in enumerate(skins):
            cx = x0 + (i + 0.5) * grp_w
            res_ev = DATA["ResNet18_3Class"]["eval"]["by_skin_type"][s]
            vgg_ev = DATA["VGG16_3Class"]["eval"]["by_skin_type"][s]
            v_res = (res_ev["per_class_tpr"]["malignant"] if metric_key == "malignant" else res_ev["macro_tpr"]) * 100
            v_vgg = (vgg_ev["per_class_tpr"]["malignant"] if metric_key == "malignant" else vgg_ev["macro_tpr"]) * 100

            # ResNet bar
            bx0, bx1 = cx - bar_w - 6, cx - 6
            by0 = y1 - (v_res / 100.0) * (y1 - y0)
            draw.rectangle([bx0, by0, bx1, y1], fill=C_RES, outline=(40, 40, 40), width=2)
            draw_text_centered(draw, (bx0 + bx1) / 2, by0 - 20, f"{v_res:.1f}%", f_val, C_RES)

            # VGG bar
            vx0, vx1 = cx + 6, cx + bar_w + 6
            vy0 = y1 - (v_vgg / 100.0) * (y1 - y0)
            draw.rectangle([vx0, vy0, vx1, y1], fill=C_VGG, outline=(40, 40, 40), width=2)
            draw_text_centered(draw, (vx0 + vx1) / 2, vy0 - 20, f"{v_vgg:.1f}%", f_val, C_VGG)

            draw_text_centered(draw, cx, y1 + 42, skin_labels[i], f_tick, C_TEXT)

        # Light vs Dark divider
        div_x = x0 + 3 * grp_w
        draw.line([div_x, y0, div_x, y1], fill=(120, 120, 120), width=3)
        draw.text((x0 + 18, y0 + 14), "Light Skin (I-III)", font=f_val, fill=C_LIGHT)
        draw.text((div_x + 18, y0 + 14), "Dark Skin (IV-VI)", font=f_val, fill=C_DARK)

    # Legend
    draw.rectangle([780, 1145, 1820, 1225], fill=(248, 249, 251), outline=(200, 205, 215), width=2)
    draw.rectangle([820, 1170, 865, 1200], fill=C_RES)
    draw.text((880, 1170), "ResNet-18 (3-Class, Acc: 79.90%)", font=f_ax, fill=C_TEXT)
    draw.rectangle([1360, 1170, 1405, 1200], fill=C_VGG)
    draw.text((1420, 1170), "VGG-16 (3-Class, Acc: 78.23%)", font=f_ax, fill=C_TEXT)
    save_all(img, "fitzc_3class_tpr_by_skin_type.png")

# ==============================================================================
# Plot 2: Light (I-III) vs Dark (IV-VI) Disparity Comparison
# ==============================================================================
def plot_light_vs_dark():
    W, H = 2500, 1200
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(26, True)
    f_tick = get_font(24, False)
    f_val = get_font(23, True)

    draw_text_centered(draw, W // 2, 50, "Light Skin (I-III, n=1,625) vs. Dark Skin (IV-VI, n=594) — 3-Class TPR Disparity", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Comparing ResNet-18 and VGG-16 Across Benign, Malignant, Non-Neoplastic, and Macro-TPR", f_sub, C_MUTED)

    for panel_idx, (mname, mkey, x0, x1) in enumerate([
        ("A. ResNet-18 (3-Class)", "ResNet18_3Class", 140, 1200),
        ("B. VGG-16 (3-Class)", "VGG16_3Class", 1360, 2420),
    ]):
        y0, y1 = 215, 980
        draw_text_centered(draw, (x0 + x1) // 2, 142, mname, f_ax, C_TEXT)
        draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
        for pct in [0, 20, 40, 60, 80, 100]:
            yy = y1 - (pct / 100.0) * (y1 - y0)
            draw.line([x0, yy, x1, yy], fill=C_GRID, width=2)
            draw.text((x0 - 72, yy - 14), f"{pct}%", font=f_tick, fill=C_MUTED)

        ev = DATA[mkey]["eval"]
        cats = [
            ("Malignant\nTPR", ev["Light_I_III"]["per_class_tpr"]["malignant"] * 100, ev["Dark_IV_VI"]["per_class_tpr"]["malignant"] * 100),
            ("Benign\nTPR", ev["Light_I_III"]["per_class_tpr"]["benign"] * 100, ev["Dark_IV_VI"]["per_class_tpr"]["benign"] * 100),
            ("Non-Neo\nTPR", ev["Light_I_III"]["per_class_tpr"]["non-neoplastic"] * 100, ev["Dark_IV_VI"]["per_class_tpr"]["non-neoplastic"] * 100),
            ("Macro\nTPR", ev["Light_I_III"]["macro_tpr"] * 100, ev["Dark_IV_VI"]["macro_tpr"] * 100),
        ]
        grp_w = (x1 - x0) / 4.0
        bar_w = grp_w * 0.30
        for i, (clabel, vl, vd) in enumerate(cats):
            cx = x0 + (i + 0.5) * grp_w
            bx0, bx1 = cx - bar_w - 6, cx - 6
            by0 = y1 - (vl / 100.0) * (y1 - y0)
            draw.rectangle([bx0, by0, bx1, y1], fill=C_LIGHT, outline=(40, 40, 40), width=2)
            draw_text_centered(draw, (bx0 + bx1) / 2, by0 - 20, f"{vl:.1f}%", f_val, C_LIGHT)

            dx0, dx1 = cx + 6, cx + bar_w + 6
            dy0 = y1 - (vd / 100.0) * (y1 - y0)
            draw.rectangle([dx0, dy0, dx1, y1], fill=C_DARK, outline=(40, 40, 40), width=2)
            draw_text_centered(draw, (dx0 + dx1) / 2, dy0 - 20, f"{vd:.1f}%", f_val, C_DARK)

            gap = vl - vd
            gap_col = (200, 30, 30) if gap > 5 else (60, 70, 85)
            draw_text_centered(draw, cx, y0 - 22, f"Gap: {gap:+.1f}%", f_val, gap_col)
            draw_text_centered(draw, cx, y1 + 42, clabel, f_tick, C_TEXT)

    draw.rectangle([820, 1080, 1680, 1155], fill=(248, 249, 251), outline=(200, 205, 215), width=2)
    draw.rectangle([860, 1102, 905, 1132], fill=C_LIGHT)
    draw.text((920, 1102), "Light Skin (Types I-III)", font=f_ax, fill=C_TEXT)
    draw.rectangle([1280, 1102, 1325, 1132], fill=C_DARK)
    draw.text((1340, 1102), "Dark Skin (Types IV-VI)", font=f_ax, fill=C_TEXT)
    save_all(img, "fitzc_3class_light_vs_dark_disparity.png")

# ==============================================================================
# Plot 3: 3-Class Per-Class TPR Heatmap (Benign, Malignant, Non-Neoplastic)
# ==============================================================================
def plot_per_class_heatmap():
    W, H = 2500, 1120
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(26, True)
    f_cell = get_font(26, True)
    f_tick = get_font(24, False)

    draw_text_centered(draw, W // 2, 50, "Per-Class TPR Across Fitzpatrick Skin Types I-VI: ResNet-18 vs. VGG-16", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Full Fitzpatrick17k-C Test Set (n=2,219; 11,098 Total Clean Images)", f_sub, C_MUTED)

    skins = ["1", "2", "3", "4", "5", "6"]
    classes = [("benign", "Benign"), ("malignant", "Malignant"), ("non-neoplastic", "Non-Neoplastic")]

    for mname, mkey, x0 in [("A. ResNet-18 (3-Class)", "ResNet18_3Class", 260), ("B. VGG-16 (3-Class)", "VGG16_3Class", 1400)]:
        cw, ch = 155, 175
        y0 = 230
        draw_text_centered(draw, x0 + 3 * cw, 175, mname, f_ax, C_TEXT)
        for j, s in enumerate(skins):
            draw_text_centered(draw, x0 + (j + 0.5) * cw, y0 - 25, f"Type {s}", f_tick, C_TEXT)
        for i, (ckey, clabel) in enumerate(classes):
            draw.text((x0 - 200, y0 + (i + 0.4) * ch), clabel, font=f_ax, fill=C_TEXT)
            for j, s in enumerate(skins):
                val = DATA[mkey]["eval"]["by_skin_type"][s]["per_class_tpr"][ckey]
                rx0, ry0 = x0 + j * cw, y0 + i * ch
                if val is None:
                    fill_c = (230, 232, 236)
                    txt = "N/A"
                    t_col = C_MUTED
                else:
                    pct = val * 100
                    # Red-Yellow-Green interpolation
                    if pct < 50:
                        r, g, b = 220, int(60 + 160 * (pct / 50.0)), 60
                    else:
                        r, g, b = int(220 - 170 * ((pct - 50) / 50.0)), int(220 - 40 * ((pct - 50) / 50.0)), 70
                    fill_c = (r, g, b)
                    txt = f"{pct:.1f}%"
                    t_col = (255, 255, 255) if pct < 35 or pct > 80 else (20, 25, 35)
                draw.rectangle([rx0, ry0, rx0 + cw, ry0 + ch], fill=fill_c, outline=(255, 255, 255), width=4)
                draw_text_centered(draw, rx0 + cw / 2, ry0 + ch / 2, txt, f_cell, t_col)
    save_all(img, "fitzc_3class_per_class_tpr_heatmap.png")

# ==============================================================================
# Plot 4: Normalized Confusion Matrices (Light vs Dark) for ResNet-18 & VGG-16
# ==============================================================================
def plot_confusion_matrices():
    W, H = 2400, 1880
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_ax = get_font(28, True)
    f_cell = get_font(26, True)
    f_tick = get_font(22, False)

    draw_text_centered(draw, W // 2, 50, "Normalized Confusion Matrices: Light (I-III) vs. Dark (IV-VI) Skin", f_title, C_TEXT)
    labels = ["Benign", "Malignant", "Non-Neo"]

    grid = [
        ("ResNet-18 — Light Skin (I-III, n=1,625)", "ResNet18_3Class", "Light_I_III", 260, 190),
        ("ResNet-18 — Dark Skin (IV-VI, n=594)", "ResNet18_3Class", "Dark_IV_VI", 1360, 190),
        ("VGG-16 — Light Skin (I-III, n=1,625)", "VGG16_3Class", "Light_I_III", 260, 1060),
        ("VGG-16 — Dark Skin (IV-VI, n=594)", "VGG16_3Class", "Dark_IV_VI", 1360, 1060),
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
    save_all(img, "fitzc_3class_confusion_matrices.png")

# ==============================================================================
# Plot 5: Training & Validation Curves (10 Epochs) for ResNet-18 & VGG-16
# ==============================================================================
def plot_training_curves():
    W, H = 2500, 1180
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(42, True)
    f_sub = get_font(26, False)
    f_ax = get_font(26, True)
    f_tick = get_font(22, False)

    draw_text_centered(draw, W // 2, 50, "Fitzpatrick17k-C (3-Class): 10-Epoch Training & Validation Curves", f_title, C_TEXT)
    draw_text_centered(draw, W // 2, 95, "Solid = Validation | Dashed = Training | Circles = Best Validation Accuracy Checkpoints", f_sub, C_MUTED)

    res_h = DATA["ResNet18_3Class"]["history"]
    vgg_h = DATA["VGG16_3Class"]["history"]

    for panel, x0, x1, key_tr, key_va, max_y, title in [
        ("acc", 140, 1200, "train_acc", "val_acc", 1.05, "A. Accuracy (ResNet-18 Best Val: 79.73% | VGG-16: 78.91%)"),
        ("loss", 1360, 2420, "train_loss", "val_loss", 1.4, "B. Cross-Entropy Loss (ResNet-18 vs. VGG-16)"),
    ]:
        y0, y1 = 180, 970
        draw_text_centered(draw, (x0 + x1) // 2, 142, title, f_ax, C_TEXT)
        draw.rectangle([x0, y0, x1, y1], outline=(50, 55, 65), width=3)
        ticks = [0.2, 0.4, 0.6, 0.8, 1.0] if panel == "acc" else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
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
            # Thin train line
            for i in range(9):
                draw.line([pts_tr[i], pts_tr[i+1]], fill=(col[0], col[1], col[2]), width=2)
            # Thick val line
            for i in range(9):
                draw.line([pts_va[i], pts_va[i+1]], fill=col, width=5)
            for px, py in pts_va:
                draw.ellipse([px-6, py-6, px+6, py+6], fill=col)

    draw.rectangle([740, 1055, 1760, 1135], fill=(248, 249, 251), outline=(200, 205, 215), width=2)
    draw.line([780, 1095, 835, 1095], fill=C_RES, width=6)
    draw.text((850, 1080), "ResNet-18 (3-Class)", font=f_ax, fill=C_TEXT)
    draw.line([1260, 1095, 1315, 1095], fill=C_VGG, width=6)
    draw.text((1330, 1080), "VGG-16 (3-Class)", font=f_ax, fill=C_TEXT)
    save_all(img, "fitzc_3class_training_curves.png")

if __name__ == "__main__":
    plot_tpr_by_skin_type()
    plot_light_vs_dark()
    plot_per_class_heatmap()
    plot_confusion_matrices()
    plot_training_curves()
    print("All 5 Fitzpatrick17k-C 3-class comparative plots generated successfully!")
