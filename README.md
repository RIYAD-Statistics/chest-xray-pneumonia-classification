# Chest X-ray Image Classification: Normal vs Pneumonia

*MAIA Medical Imaging Mini-Project | Educational Research Prototype*

This repository contains a reproducible baseline workflow for binary chest X-ray classification (**Normal** vs. **Pneumonia**) using an ImageNet-pretrained **ResNet18** model in PyTorch on the [mus2026/chest-xray-pneumonia](https://huggingface.co/datasets/mus2026/chest-xray-pneumonia) dataset.

> **Disclaimer:** This project is an educational and portfolio prototype only. It is **not** a clinically validated diagnostic tool and must not be used for medical diagnosis, screening, or treatment decisions.

---

## Dataset & Preprocessing

- **Dataset:** `mus2026/chest-xray-pneumonia` (5,863 pediatric chest X-ray images across `NORMAL` [0] and `PNEUMONIA` [1] classes, originally based on Kermany et al.).
- **Split Sizes:**
  - **Train:** 5,216 images
  - **Validation:** 16 images
  - **Test:** 624 images
- **Preprocessing & Augmentation:**
  - Converted images to RGB and resized to `224 x 224`.
  - Applied `RandomRotation(5)` on the training set.
  - Normalized using ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
  - Used class-weighted `CrossEntropyLoss` and `AdamW` (`lr=1e-4`, `weight_decay=1e-4`) for 5 epochs on GPU (`T4`), selecting the checkpoint with the lowest validation loss (`0.0780` at epoch 2).

---

## Evaluation Results (Held-Out Test Split, n = 624)

- **Test Accuracy:** `0.8526` (85.26%)
- **ROC-AUC:** `0.9623`
- **Pneumonia (Class 1):** Precision `0.81`, Recall / Sensitivity `0.99` (`0.9949`), F1-score `0.89` (`0.8940`)
- **Normal (Class 0):** Precision `0.99`, Recall `0.62`, F1-score `0.76`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.99 | 0.62 | 0.76 | 234 |
| **Pneumonia** | 0.81 | 0.99 | 0.89 | 390 |
| **Macro Avg** | 0.90 | 0.81 | 0.83 | 624 |
| **Weighted Avg** | 0.88 | 0.85 | 0.84 | 624 |

### Plots & Visual Outputs

Visualizations (test-set confusion matrix and training/validation loss curves) are generated in **Section 8** of [MAIA_Chest_Xray_Pneumonia_Classification.ipynb](./MAIA_Chest_Xray_Pneumonia_Classification.ipynb), and metrics/checkpoint artifacts (`test_metrics.json`, `training_history.json`, `resnet18_chest_xray.pth`) are saved in **Section 9**.

---

## Key Interpretation & Limitations

- **High Sensitivity, Lower Normal Recall:** The model achieves strong ranking (`ROC-AUC = 0.9623`) and catches nearly all Pneumonia cases (`recall = 0.9949`), but Normal recall is `0.62`, meaning a notable share of Normal chest X-rays are predicted as Pneumonia (false positives).
- **Small Validation Split:** The provided validation split contains only 16 images, which makes validation loss/accuracy noisy across epochs.
- **Domain & Generalizability Limits:** The dataset consists of pediatric images from a single clinical setting and may not generalize to adult populations, other hospitals, scanners, or populations. Future work should verify patient-level splits, evaluate on external datasets, calibrate probabilities, and include interpretability/expert review.
