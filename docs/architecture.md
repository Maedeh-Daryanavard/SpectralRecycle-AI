# System Architecture

SpectralRecycle AI consists of three complementary components.

## RGB Segmentation

A lightweight U-Net with 482,839 trainable parameters generates seven-class semantic segmentation masks from 256 × 256 RGB images.

## Spectral Classification

Random Forest feature importance is used to rank 224 spectral bands. The selected 20 bands are processed using Standard Normal Variate normalization, standardization, and an RBF-SVM classifier.

## Region-Level Multimodal Fusion

1. Generate an RGB segmentation mask.
2. Extract connected foreground components.
3. Apply morphological erosion to obtain region cores.
4. Extract mean hyperspectral signatures.
5. Predict material categories using the spectral classifier.
6. Apply margin-gated spectral label refinement.
7. Generate the final segmentation mask.

The selected fusion configuration uses four erosion iterations and a minimum SVM decision margin of 1.0.

The combined model artifact size is approximately 1.99 MiB.