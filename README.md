# MAIA Medical Imaging Mini-Project

## Project title
**Chest X-ray Image Classification: Normal vs Pneumonia Using Transfer Learning**

## Objective
Build an educational binary image-classification baseline using a public pediatric chest X-ray dataset and a ResNet18 model.

## Dataset
- Hugging Face dataset: https://huggingface.co/datasets/mus2026/chest-xray-pneumonia
- Dataset card describes 5,863 pediatric chest X-ray images in Normal/Pneumonia categories.
- Original dataset citation: Kermany, D., Zhang, K., & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data, V2. https://doi.org/10.17632/rscbjbr9sj.2

## Tools
Python, PyTorch, torchvision, Hugging Face Datasets, scikit-learn, Matplotlib, Seaborn, Google Colab.

## Method
1. Load and inspect the dataset and class labels.
2. Resize and normalize images.
3. Train an ImageNet-pretrained ResNet18 classifier.
4. Select the best checkpoint using validation loss.
5. Evaluate on the held-out test split.
6. Report accuracy, precision, recall/sensitivity, F1-score, ROC-AUC, and confusion matrix.

## How to run
1. Open the `.ipynb` notebook in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (if available).
3. Run cells from top to bottom.
4. Save/download the `outputs` folder after training.

## Limitations and responsible use
This is an educational portfolio project, not a clinical diagnostic system. The dataset is pediatric and comes from a specific clinical setting. It may not generalise to adults, other hospitals, scanners, or populations. Do not use predictions for patient care. A clinical study would require independent external validation, patient-level split checks, calibration, bias analysis, and expert review.

## Project status
**Starter package prepared; model training and result generation must be completed by running the notebook.** Do not claim any metrics or completed experiments until you have run it successfully.

## Suggested CV / motivation-letter wording (use only after running the project)
"Developed an educational chest X-ray image-classification project using Python and PyTorch. Applied image preprocessing and transfer learning with ResNet18 to distinguish Normal and Pneumonia images, and evaluated performance using precision, recall, F1-score, ROC-AUC, and a confusion matrix."

Replace this wording with the actual work completed and verified results. If you only run part of the notebook, describe only that part.
