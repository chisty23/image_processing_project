# CSE420 Pneumonia Image Processing Project

**Task:** Classify chest X-ray images as NORMAL or PNEUMONIA.

**Image processing method:** Prewitt edge detection.

The submission notebook compares two DenseNet121 experiments:
1. Original X-ray images (baseline).
2. Prewitt-processed X-ray images (proposed method).

Both experiments use the same train/validation/test folders, initial model weights, model architecture, optimizer, learning rate, batch size, epoch limit and evaluation metrics.

## Dataset folders

```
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

## Run

Open [CSE420_Pneumonia_Colab_Ready.ipynb](CSE420_Pneumonia_Colab_Ready.ipynb) in Google Colab, select a GPU runtime, place the dataset at `/content/drive/MyDrive/chest_xray`, and run the notebook from top to bottom.

Results are saved in `CSE420_Pneumonia_Results/` in Google Drive.
