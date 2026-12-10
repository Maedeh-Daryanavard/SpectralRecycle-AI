# Experimental Methodology

## Data Partitioning

The dataset is divided into sequence-disjoint training, validation, and test subsets containing 61, 13, and 14 acquisition sequences, respectively.

## Spectral Classification

PLS-DA, RBF-SVM, and Random Forest classifiers are compared using validation Macro F1.

Spectral subsets containing 10, 20, 50, 100, and 224 bands are evaluated. The 20-band configuration is selected based on validation performance.

## RGB Segmentation

The lightweight U-Net is trained for 15 epochs using AdamW, weighted cross-entropy, and spatial augmentation. The checkpoint is selected using validation foreground mIoU.

## Multimodal Fusion

Thirty-five erosion and decision-margin configurations are evaluated on the validation set. The selected configuration is compared with RGB-only segmentation and direct fusion on the test partition.

## Evaluation Metrics

- Accuracy and balanced accuracy
- Macro F1 and weighted F1
- Pixel accuracy
- Mean IoU and foreground mIoU
- Dice coefficient
- Per-class performance
- CPU processing latency
- Serialized model artifact size

Detailed experimental results are available in the `results/` directory.

The refactored pipeline separates training, validation, and test sequences. However, earlier exploratory experiments used the same underlying dataset; the results should not be interpreted as independent external validation.