# CSE420 Individual Image Processing Project

## Pneumonia Classification Using Chest X-ray Images

This individual experiment compares an original-image baseline with three image-processing techniques from the CSE420 course outline:

1. **Mean (average) filter** — 3 × 3
2. **Sobel edge detection** — 3 × 3 horizontal and vertical kernels
3. **Laplacian filter** — 3 × 3

The following six techniques are excluded as instructed: Contrast Stretching, Gamma Correction, Difference of Gaussians, Gaussian Filter, Histogram Equalization, and High-Boost Filter.

## Main notebook

Open [CSE420_Moin_Uddin_Chisty_2210238.ipynb](CSE420_Moin_Uddin_Chisty_2210238.ipynb) in Google Colab and run all cells from top to bottom.

The notebook includes:
- Dataset folder validation, image counts, and class distribution
- Sample X-ray inspection and basic image statistics
- Individual implementation of all three filters
- Original-versus-filtered image visual comparison
- Four controlled DenseNet121 experiments: Original, Mean, Sobel, and Laplacian
- Accuracy, precision, sensitivity, specificity, F1-score, and ROC-AUC
- Confusion matrices, ROC curves, and metric comparison
- Automatic saving of model weights, metrics, plots, and experiment summary

## Dataset

The dataset is in the supplied Google Drive folder:

https://drive.google.com/drive/folders/1VoxXPjuY4_-DguIHA6urRPuWTh7w5lvc

The expected structure is:

```text
chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

In Colab, mount Google Drive and set `DATA_DIR` in Section 3 to the folder that contains `train`, `val`, and `test`. If the shared folder is not visible under MyDrive, add a Google Drive shortcut to MyDrive first.

## Experimental controls

All four conditions use the same dataset partitions, image size (224 × 224), DenseNet121 architecture, copied starting weights, batch size (16), Adam optimizer, learning rate (0.0001), loss function, epoch limit, early-stopping rule, and test metrics. The test set is used only for final evaluation.

## Results

The notebook saves outputs to `MyDrive/CSE420_Pneumonia_Results`. All scores and conclusions are generated after execution; this repository does not contain fabricated results.

## Individual evidence

After a successful run, prepare the individual evidence PDF using the screenshots listed in [INDIVIDUAL_SUBMISSION_CHECKLIST.md](INDIVIDUAL_SUBMISSION_CHECKLIST.md).

**Academic note:** This is a classroom image-classification experiment, not a medical diagnosis system.
