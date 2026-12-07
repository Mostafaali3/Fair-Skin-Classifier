# Experiment Notebooks

All notebooks below are designed to run on Google Colab (T4 GPU) and follow the shared preprocessing (`Resize(256) -> CenterCrop(224) -> ImageNet Normalize`) and evaluation protocol documented in [`docs/Fitzpatrick17k_Team_Reproducibility_Guide.pdf`](../docs/Fitzpatrick17k_Team_Reproducibility_Guide.pdf).

| Notebook | Paradigm | Dataset / Task | Summary |
| :--- | :--- | :--- | :--- |
| [`Fitzpatrick17kC_Group_DRO.ipynb`](Fitzpatrick17kC_Group_DRO.ipynb) | **In-Processing (Group DRO)** | `Fitzpatrick17k-C` (11,098 images, 3 classes) | Controlled ERM vs. 2-group Skin DRO vs. 6-group Skin×Class DRO on ResNet-18 & VGG-16 (`seed=42`). |
| [`Fitzpatrick17kC_3Class_Reweighing.ipynb`](Fitzpatrick17kC_3Class_Reweighing.ipynb) | **Pre-Processing (Reweighing)** | `Fitzpatrick17k-C` (11,098 images, 3 classes) | Inverse-frequency sample reweighing experiments across skin groups and classes. |
| [`Fitzpatrick17kC_3Class_Threshold_Adjustment.ipynb`](Fitzpatrick17kC_3Class_Threshold_Adjustment.ipynb) | **Post-Processing (Thresholds)** | `Fitzpatrick17k-C` (11,098 images, 3 classes) | Validation-tuned per-skin-group decision thresholds to equalize TPR across Light vs. Dark skin. |
| [`Fitzpatrick17k_ResNet18_114Class_Baseline.ipynb`](Fitzpatrick17k_ResNet18_114Class_Baseline.ipynb) | **Exploratory Baseline** | `Fitzpatrick17k-C` (11,394 images, 114 classes) | Fine-grained 114-condition ResNet-18 baseline and per-diagnosis TPR audit. |
| [`main_baseline/11098_deduplicated_fitzc/`](main_baseline/11098_deduplicated_fitzc/) | **3-Class Clean Baseline** | `Fitzpatrick17k-C` (11,098 images, 3 classes) | ResNet-18 & VGG-16 3-class baseline notebook, script, and saved metrics JSON. |
| [`main_baseline/16012_full_raw/`](main_baseline/16012_full_raw/) | **3-Class Raw Baseline** | Full Fitzpatrick17k (16,012 images, 3 classes) | Full raw 16,012-image baseline script and metrics JSON used in the data-leakage audit. |
