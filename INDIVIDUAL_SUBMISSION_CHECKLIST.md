# CSE420 Individual Submission Checklist

**Student:** Moin Uddin Chisty  
**Student ID:** 2210238  
**Course:** CSE420 – Image Processing

## Files

- Main Colab notebook: `CSE420_Moin_Uddin_Chisty_2210238.ipynb`
- This checklist: `INDIVIDUAL_SUBMISSION_CHECKLIST.md`
- Generated experiment outputs: `MyDrive/CSE420_Pneumonia_Results`

## Before running

1. Open the notebook in Google Colab.
2. Select a GPU runtime if one is available.
3. Run the install and import cells.
4. Mount Google Drive.
5. Set `DATA_DIR` to the folder containing `train`, `val`, and `test`.
6. Confirm that all six class folders are found and image counts are printed.
7. Inspect the sample X-rays before continuing.

If the shared Drive folder is not visible in `MyDrive`, open the supplied Drive link and add a shortcut to MyDrive. Then update `DATA_DIR` to the shortcut's mounted path.

## Individual implementation

The notebook implements exactly these three techniques:

- Mean (average) filter, 3 × 3
- Sobel edge detection, 3 × 3 X and Y kernels
- Laplacian filter, 3 × 3

The six excluded techniques are not implemented: Contrast Stretching, Gamma Correction, Difference of Gaussians, Gaussian Filter, Histogram Equalization, and High-Boost Filter.

## Experiment design

The four conditions are Original, Mean filter, Sobel, and Laplacian. Each condition uses the same dataset partitions, DenseNet121 model structure, starting weights, image dimensions, batch size, optimizer, learning rate, loss, epoch limit, early stopping, and test metrics.

Do not change the test set or use test results to tune training. Do not enter or invent metric values manually.

## Screenshots for the individual evidence PDF

Capture these after the notebook has run successfully:

1. Dataset folder counts for train, validation, and test.
2. Sample X-ray images and dataset analysis output.
3. The three filter implementation code cells.
4. Original, Mean, Sobel, and Laplacian visual comparison.
5. Training output for the four conditions.
6. Final test metric comparison table.
7. Confusion matrices.
8. ROC curve comparison.
9. Final hypothesis review and saved-results summary.

Keep the notebook cell outputs visible in the screenshots. Do not use screenshots containing error messages or unfinished training.

## Final checks

- [ ] Notebook runs from top to bottom.
- [ ] All six dataset folders are detected.
- [ ] Three filter outputs are visible.
- [ ] All four experiments finish.
- [ ] Metrics and plots are generated from the test set.
- [ ] Results folder is saved in Google Drive.
- [ ] Notebook is saved with execution outputs.
- [ ] Individual evidence PDF contains the screenshots above.

The unified IEEE report is a group deliverable. This checklist covers the user's individual notebook and individual execution evidence only.
