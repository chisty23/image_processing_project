# CSE420 Image Processing Project

## Pneumonia Classification from Chest X-ray Images

This project compares two image-processing conditions for a binary chest X-ray classification task:

1. Original chest X-ray images.
2. Chest X-ray images processed with the **Prewitt edge detector**.

Both experiments use DenseNet121 with the same starting weights, dataset splits, image size, batch size, optimizer, learning rate, and evaluation method. The test set is kept for final evaluation.

## Main submission

Open **[CSE420_Moin_Uddin_Chisty_2210238.ipynb](CSE420_Moin_Uddin_Chisty_2210238.ipynb)** in Google Colab and run the cells from top to bottom.

The notebook includes:
- Dataset folder checks and image counts
- Sample image inspection and simple intensity analysis
- Prewitt edge detection with the two 3 × 3 kernels
- Original and processed image comparison
- Controlled DenseNet121 training
- Accuracy, precision, sensitivity, specificity, F1-score, and ROC-AUC
- Training curves, confusion matrices, ROC curves, and prediction examples
- Saved models, plots, and metric files

## Dataset folders

Place the dataset folder named `chest_xray` in Google Drive under `MyDrive`, or beside the notebook.

The folder structure must be:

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

The notebook checks for all six class folders before training.

## Requirements

Google Colab with a GPU runtime is recommended. For a local environment, install the packages listed in `requirements.txt`.

## Results

The notebook saves its output files in `CSE420_Pneumonia_Results`. Results are created only after the notebook is run. No accuracy or performance values are assumed in advance.

**Note:** This is an academic image-classification experiment. It is not a medical diagnosis system.
