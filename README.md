# Fair Skin Classifier: Auditing Data Leakage & Debiasing Dermatology AI Across Skin Tones

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset: Fitzpatrick17k-C](https://img.shields.io/badge/Dataset-Fitzpatrick17k--C-2EA44F)](https://zenodo.org/records/12739457)
[![Final Report](https://img.shields.io/badge/PDF-Final%20Report-B31B1B?logo=adobeacrobatreader&logoColor=white)](docs/EECS6320_Final_report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **End-to-end fairness audit, data-leakage investigation, and algorithmic debiasing (FairTune & Group DRO) for 3-class dermatology lesion classification (`benign`, `malignant`, `non-neoplastic`) across Fitzpatrick Skin Types I–VI.**  
> *York University — EECS 6320: Fairness and Bias in Artificial Intelligence*

---

## Executive Highlights

Standard Empirical Risk Minimization (ERM) vision models trained on dermatology benchmarks exhibit clinically dangerous sensitivity disparities on darker skin tones—and naive evaluation on raw benchmarks can silently **hide** those disparities due to duplicate-image leakage.

- **Data Leakage Audit (`16,012` Raw vs. `11,098` Deduplicated `Fitzpatrick17k-C`)**: Removing ~5,183 duplicate and erroneous images exposes true generalization bias against Dark Skin (Types IV–VI): VGG-16's **Benign TPR Gap** flips from `-4.63%` to **`+13.08%`**, its **Macro-TPR Gap** widens from `-0.56%` to **`+5.99%`**, and **Type VI malignant sensitivity** collapses to **`40.0%` (ResNet-18)** and **`20.0%` (VGG-16)**.
- **Strongest Debiasing Win (`Skin-group DRO` on VGG-16)**: Lifts **Dark-skin malignant recall** from **`42.1%` -> `50.9%` (+8.8 pp)**, cuts the **Malignant Equal Opportunity Gap** by more than half (**`+12.7 pp` -> `+5.5 pp`**), more than doubles Dark-skin benign recall (`6.8%` -> `16.4%`), and closes the **Macro-TPR gap** (**`+6.2 pp` -> `-0.2 pp`**) *without degrading Light-skin sensitivity*.
- **Minimax Parameter-Efficient Tuning (`FairTune*` on ResNet-18)**: Bi-level validation-guided mask search (`mask = [0, 1, 1, 1]`) over frozen ImageNet features elevates both **Overall AUC (`0.81`)** and **Worst-Group AUC (`0.80`)** above Full Fine-Tuning (`0.78 / 0.77`), illustrating the trade-off between minimax utility and parity gap (`0.035`).
- **Clinical Safeguard Discovery (Leveling-Down Failure Mode)**: 6-group `Skin × Class DRO` shrinks VGG-16's malignant gap to `+0.6 pp` *only by collapsing cancer recall to `~16%` in both groups* (`77.2%` of malignant cases misclassified as `non-neoplastic`), proving parity gaps must never be evaluated apart from per-group clinical sensitivity.

📄 **Read the complete 18-page research report:** [`docs/EECS6320_Final_report.pdf`](docs/EECS6320_Final_report.pdf)

---

## Key Results & Visual Analysis

### 1. Model Adaptation Benchmark (ResNet-18, Full 16,012 Images)

Evaluating four adaptation strategies (80/10/10 split, `Adam`, `lr = 1e-4`, `batch_size = 16`, 10 epochs) confirmed that **Full Fine-Tuning** delivers the strongest baseline predictive performance:

| Architecture | Adaptation Method | Accuracy | Weighted Prec. | Weighted Rec. | Weighted F1 | Macro-F1 | Macro-AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | Training from Scratch | 74.0% | 70.0% | 74.0% | 70.8% | 0.4984 | 0.737 |
| ResNet-18 | Linear Readout | 78.3% | 76.8% | 78.4% | 76.4% | 0.6000 | 0.820 |
| ResNet-18 | PEFT | 80.5% | 79.0% | 80.5% | 79.3% | 0.6490 | 0.857 |
| **ResNet-18** | **Full Fine-Tuning** | **82.6%** | **82.1%** | **82.6%** | **82.3%** | **0.7100** | **0.880** |

---

### 2. Data Leakage Audit: Raw `16,012` vs. Deduplicated `Fitzpatrick17k-C` (`11,098`)

Comparing **Full Raw Fitzpatrick17k** (`16,012` valid-FST images, `2,402` test) against **Cleaned, Leakage-Free `Fitzpatrick17k-C`** (`11,098` valid-FST images, `2,219` test) reveals how duplicate overlap masks aggregate bias while malignant disparities persist across both datasets:

| Dataset Split | Model | Overall Acc | Light Mal. TPR | Dark Mal. TPR | **Malignant EO Gap** | **Benign EO Gap** | **Macro-TPR Gap** | Type VI Mal. TPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `16,012` *(with duplicates)* | ResNet-18 | 81.77% | 54.84% | 47.37% | **+7.47 pp** | -4.76 pp | -0.11 pp | — |
| Raw `16,012` *(with duplicates)* | VGG-16 | 79.64% | 46.77% | 40.79% | **+5.98 pp** | -4.63 pp | -0.56 pp | — |
| **Cleaned `11,098` (`Fitzpatrick17k-C`)** | **ResNet-18** | **79.90%** | **58.21%** | **56.14%** | **+2.07 pp** | **+3.95 pp** | **+1.08 pp** | **40.00%** |
| **Cleaned `11,098` (`Fitzpatrick17k-C`)** | **VGG-16** | **78.23%** | **49.63%** | **43.86%** | **+5.77 pp** | **+13.08 pp** | **+5.99 pp** | **20.00%** |

> *Signed Equal Opportunity Gap = $\text{TPR}_{\text{Light (I–III)}} - \text{TPR}_{\text{Dark (IV–VI)}}$. Positive values indicate lower sensitivity on darker skin tones.*

![Fitzpatrick17k-C Per-Skin-Type TPR](assets/figures/fitzc_3class_tpr_by_skin_type.png)
*Figure 1: Malignant TPR and 3-class Macro-TPR across Fitzpatrick Skin Types I–VI on the deduplicated Fitzpatrick17k-C test set (`n = 2,219`), exposing severe sensitivity collapse on Type VI skin.*

<details>
<summary><b>Click to view additional baseline audit charts (16k TPR & EO Gap, ROC Curves, Per-Class Heatmap, Confusion Matrices)</b></summary>
<br>

![Full 16k TPR and Equal Opportunity Gap](assets/figures/fitz16k_tpr_and_eo_gap.png)
![Fitzpatrick17k-C Per-Class TPR Heatmap](assets/figures/fitzc_3class_per_class_tpr_heatmap.png)
![Full 16k One-vs-Rest ROC Curves](assets/figures/fitz16k_roc_curves.png)
![Fitzpatrick17k-C Normalized Confusion Matrices](assets/figures/fitzc_3class_confusion_matrices.png)

</details>

---

### 3. Algorithmic Debiasing: FairTune & Group DRO

We evaluated two primary in-processing debiasing paradigms—**FairTune** (parameter-efficient validation-guided mask search over frozen ResNet-18 stages) and **Group DRO** (exponentiated-gradient loss reweighting on `Fitzpatrick17k-C`, `seed = 42`)—alongside exploratory **Pre-Processing Reweighing** and **Post-Processing Threshold Adjustment** notebooks.

#### Executive Summary of Debiasing Outcomes

| Method | Architecture | Before -> After (Key Metrics) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **FairTune\*** (`mask [0, 1, 1, 1]`) | ResNet-18 | Full FT: `0.78` Overall / `0.77` Min AUC (`0.012` gap) -> **`0.81` Overall / `0.80` Min AUC** (`0.035` gap) | Elevates worst-group & overall AUC (minimax gain) with frozen backbone, but widens AUC parity gap. |
| **Skin-group DRO (2 groups)** | **VGG-16** | **Mal. Gap: `+12.7` -> `+5.5 pp`**; **Macro Gap: `+6.2` -> `-0.2 pp`**; **Dark Mal. TPR: `42.1%` -> `50.9%`** | **Strongest debiasing win**: halves cancer gap and closes Macro-TPR gap without harming Light skin. |
| Skin-group DRO (2 groups) | ResNet-18 | Dark Mal. TPR: `50.9%` -> `52.6%`; Light Mal. TPR: `53.0%` -> `61.6%` (`+2.1` -> `+8.9 pp` gap) | Architecture-dependent: both groups improve, but Light skin improves faster. |
| Skin-by-class DRO (6 groups) | VGG-16 | Mal. Gap: `+12.7` -> `+0.6 pp`, but Mal. TPR collapses to `16.4%` (Light) / `15.8%` (Dark) | **Failure mode (leveling down)**: small gap achieved via majority-class (`non-neoplastic`) collapse. |

![Group DRO Before vs After TPR](assets/figures/group_dro_before_after_tpr.png)
*Figure 2: Class-specific and Macro-TPRs before (matched ERM) and after Skin-group DRO on the cleaned Fitzpatrick17k-C test set (`n = 2,219`).*

![VGG-16 Confusion Matrices under ERM, Skin-group DRO, and Skin-by-class DRO](assets/figures/group_dro_vgg16_confusion_matrices.png)
*Figure 3: Row-normalized VGG-16 confusion matrices by skin group across ERM, Skin-group DRO, and 6-group Skin-by-class DRO, illustrating both the clinical gain of Skin-group DRO and the majority-class collapse failure mode of 6-group DRO.*

---

## Repository Structure

```text
Fair-Skin-Classifier/
├── README.md                                  # Project overview, key findings & reproducibility guide
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Excludes raw datasets, images & .pth checkpoints
├── assets/
│   └── figures/                               # Publication-ready 300-DPI baseline & debiasing figures
├── docs/
│   ├── README.md                              # Documentation index
│   ├── EECS6320_Final_report.pdf              # Full 18-page final research report
│   ├── Fitzpatrick17k-C_ResNet18_Baseline_Fairness_Report.pdf
│   ├── Fitzpatrick17k_Team_Reproducibility_Guide.pdf
│   └── Team3_Report.pdf
├── src/
│   ├── train_baseline_fitzpatrick17k_full.py  # Full 16,012-image 3-class baseline & fairness audit
│   ├── train_baseline_fitzpatrick17k_c.py     # Deduplicated 11,098-image Fitzpatrick17k-C baseline
│   ├── load_baselines.py                      # PyTorch model builders & `.pth` checkpoint loader
│   └── plotting/
│       ├── generate_fitz16k_plots.py          # Regenerates 16,012-image baseline plots
│       └── generate_fitzc_3class_plots.py     # Regenerates 11,098-image Fitzpatrick17k-C plots
├── results/
│   ├── fitz16k_3class_metrics.json            # Full 16,012-image training logs & fairness metrics
│   └── fitzpatrick17k_c_full_3class_metrics.json # Deduplicated 11,098-image logs & fairness metrics
└── notebooks/
    ├── README.md                              # Notebook guide
    ├── Fitzpatrick17kC_Group_DRO.ipynb        # In-processing: Skin-group & Skin-by-class Group DRO
    ├── Fitzpatrick17kC_3Class_Reweighing.ipynb # Pre-processing: Sample reweighing experiments
    ├── Fitzpatrick17kC_3Class_Threshold_Adjustment.ipynb # Post-processing: Per-group threshold tuning
    ├── Fitzpatrick17k_ResNet18_114Class_Baseline.ipynb # Exploratory 114-class diagnosis baseline
    └── main_baseline/                         # Archived baseline notebooks & metrics by split
```

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/Mostafaali3/Fair-Skin-Classifier.git
cd Fair-Skin-Classifier
pip install -r requirements.txt
```

### 2. Data Access (No Manual Scraping Required)

Both standalone training scripts in `src/` automatically download the official, publicly archived **Fitzpatrick17k** and **Fitzpatrick17k-C** resources from Zenodo and SFU:
- **Deduplicated `Fitzpatrick17k-C.csv`** (`11,394` clean rows / `11,098` valid FST): [Zenodo Record 12739457](https://zenodo.org/records/12739457)
- **Complete 16,577-Image Archive** (`Fitzpatrick17k_CategorizedAbbrvs.zip`): [Zenodo Record 11101338](https://zenodo.org/records/11101338) & [SFU Dermatology Critique Page](https://derm.cs.sfu.ca/critique/)
- **Pretrained Team Checkpoints & Drive Mirror**: [Shared Google Drive](https://drive.google.com/drive/folders/1OesLLCKN0pk2ud0UNqRINMFTxkVkd6VR?usp=share_link)

### 3. Run Baselines or Regenerate All Plots

```bash
# Train & evaluate ResNet-18 and VGG-16 on the deduplicated Fitzpatrick17k-C benchmark (11,098 images)
python src/train_baseline_fitzpatrick17k_c.py

# Train & evaluate ResNet-18 and VGG-16 on the full raw dataset (16,012 images) for leakage comparison
python src/train_baseline_fitzpatrick17k_full.py

# Regenerate all 300-DPI figures from saved JSON metrics in results/
python src/plotting/generate_fitz16k_plots.py
python src/plotting/generate_fitzc_3class_plots.py
```

### 4. Load Trained Checkpoints in PyTorch

```python
from src.load_baselines import build_resnet18_3class, build_vgg16_3class, EVAL_TRANSFORM

resnet = build_resnet18_3class("path/to/fitzc_full_resnet18_3class.pth", device="cuda")
vgg16 = build_vgg16_3class("path/to/fitzc_full_vgg16_3class.pth", device="cuda")
```

---

## Ethical Considerations & Limitations

- **Fitzpatrick Skin Type $\neq$ Race**: The Fitzpatrick scale measures dermatological sun-reactivity (Types I–VI) and is not a proxy for self-identified race or ethnicity.
- **Clinical Sensitivity Over Blind Parity**: As our 6-group DRO experiment demonstrated, optimizing solely for a near-zero parity gap can induce *leveling down* (collapsing cancer detection in all groups). Fairness interventions in clinical AI must always be audited alongside per-group sensitivity (TPR) and confusion matrices.
- **Sample-Size Skew**: Type VI skin remains severely underrepresented in public dermatology atlases (`n = 77` in the cleaned test set), emphasizing the need for larger, prospectively collected diverse clinical datasets.

---

## Team & Contributors

**Atena Parsa** · **Moayad Hussain** · **Mostafa Mahmoud** · **Ooseoje Adeoye** · **Paavni Singh** · **Sadra Hosseini**  
*Department of Electrical Engineering & Computer Science, York University*

## References

1. Groh et al., *"Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset,"* CVPRW 2021.
2. Abhishek, Jain, & Hamarneh, *"Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets,"* Nature Scientific Data, 2025.
3. Dutt et al., *"FairTune: Optimizing Parameter Efficient Fine Tuning for Fairness in Medical Image Analysis,"* ICLR 2024.
4. Sagawa et al., *"Distributionally Robust Neural Networks for Group Shifts (Group DRO),"* ICLR 2020.
