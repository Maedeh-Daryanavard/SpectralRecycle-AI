# SpectralRecycle-AI

**Lightweight RGB–Hyperspectral Material Segmentation for Intelligent Waste Sorting**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-blue)
![Tests](https://img.shields.io/badge/Local%20Tests-32%20Passed-brightgreen)
![Inference](https://img.shields.io/badge/Inference-CPU-green)

## Overview

SpectralRecycle AI is an applied computer vision and machine learning project for intelligent waste sorting using RGB and hyperspectral imaging.

The project investigates how complementary spectral information can improve material recognition while maintaining low computational complexity for potential resource-constrained applications.

It integrates a lightweight U-Net, spectral feature selection, machine learning classification, and adaptive region-level multimodal fusion into a modular training, evaluation, and inference pipeline.

## Key Achievements

- **91.07%** reduction in spectral input features.
- **87.05%** reduction in spectral classifier artifact size.
- **1.88×** faster spectral CPU inference.
- **98.6%** of baseline spectral Macro F1 retained.
- **9.93%** relative improvement in test foreground mIoU through multimodal fusion.
- **1.99 MiB** combined model artifact size.
- **11.59 FPS** multimodal CPU processing, excluding file loading.
- **32/32** automated tests passed locally.

## System Architecture

```mermaid
flowchart TD
    A[RGB Image] --> B[Lightweight U-Net]
    B --> C[Semantic Segmentation]
    C --> D[Connected Component Extraction]
    D --> E[Region Erosion]

    F[Hyperspectral Cube - 224 Bands] --> G[Selected 20 Bands]
    G --> H[Region Spectrum Extraction]
    E --> H
    H --> I[SNV and Standardization]
    I --> J[RBF-SVM Classification]
    J --> K[Margin-Gated Fusion]
    C --> K
    K --> L[Refined Material Segmentation]
```

## Key Features

- RGB semantic segmentation using a lightweight U-Net.
- Hyperspectral material classification using PLS-DA, SVM, and Random Forest.
- Random Forest-based spectral band selection.
- Region-level RGB–HSI fusion.
- Morphological erosion for spectral region extraction.
- Validation-based fusion parameter optimization.
- Sequence-disjoint experimental evaluation.
- CPU inference and computational benchmarking.
- Modular Python implementation.
- Automated testing and GitHub Actions CI configuration.

## Dataset

The project uses the [SpectralWaste Segmentation dataset](https://huggingface.co/datasets/Voxel51/SpectralWaste-Segmentation).

| Property | Value |
|---|---:|
| Multimodal samples | 852 |
| Acquisition sequences | 88 |
| Hyperspectral bands | 224 |
| Image resolution | 256 × 256 |
| Foreground material classes | 6 |
| Total segmentation classes | 7 |

Material categories: film, basket, cardboard, video tape, filament, and bag.

### Sequence-Disjoint Splitting

| Split | Images | Sequences |
|---|---:|---:|
| Training | 603 | 61 |
| Validation | 119 | 13 |
| Test | 130 | 14 |

See [Dataset Documentation](data/README.md) for setup instructions and attribution.

## Experimental Results

### 1. Spectral Band Optimization

The spectral classifier uses region-averaged spectra extracted from annotated material masks.

| Metric | 224 Bands | 20 Bands |
|---|---:|---:|
| Test accuracy | 78.77% | 78.21% |
| Test Macro F1 | 73.65% | 72.62% |
| Batch inference latency | 11.70 ms | 6.24 ms |
| Model artifact size | 882.27 KiB | 114.25 KiB |

The optimized classifier reduces spectral input dimensionality by 91.07% while retaining 98.6% of baseline Macro F1.

![Spectral band optimization](assets/band_performance_comparison.png)

![Spectral classifier comparison](assets/final_test_comparison.png)

### 2. Lightweight RGB Segmentation

The RGB segmentation model uses a compact U-Net architecture with 482,839 trainable parameters.

| Metric | Test Result |
|---|---:|
| Pixel accuracy | 82.75% |
| Mean IoU | 34.45% |
| Foreground mIoU | 25.96% |
| Foreground Dice | 39.05% |
| Model artifact size | 1.88 MiB |

![RGB training history](assets/rgb_training_history.png)

### 3. Multimodal Fusion

The proposed fusion strategy uses RGB-predicted regions to extract hyperspectral signatures and selectively refine material labels using SVM decision margins.

| Metric | RGB-only | Direct Fusion | Optimized Fusion |
|---|---:|---:|---:|
| Pixel accuracy | 82.75% | 83.82% | 83.68% |
| Mean IoU | 34.45% | 36.50% | 36.66% |
| Foreground mIoU | 25.96% | 28.35% | **28.53%** |
| Foreground Dice | 39.05% | 40.54% | **40.83%** |
| Median processing latency | 59.58 ms | 95.12 ms | 86.31 ms |
| Processing FPS | 16.78 | 10.51 | 11.59 |

Optimized fusion improves foreground mIoU by approximately 2.58 percentage points, corresponding to a 9.93% relative improvement over RGB-only segmentation.

![Multimodal fusion comparison](assets/fusion_test_comparison.png)

![Per-class performance](assets/fusion_test_per_class.png)

### 4. Fusion Optimization

Fusion parameters are selected on the validation set using morphological erosion and SVM decision-margin thresholds.

![Fusion optimization](assets/fusion_optimization_heatmap.png)

## Repository Structure

```text
SpectralRecycle-AI/
├── .github/workflows/
├── assets/
├── configs/
├── data/
├── docs/
├── models/
├── notebooks/
├── results/
├── scripts/
├── src/
├── tests/
├── requirements.txt
├── requirements-torch-cpu.txt
├── pytest.ini
├── LICENSE
└── README.md
```

## Installation

Python 3.12 is recommended.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements-torch-cpu.txt
python -m pip install -r requirements.txt
```

Configure the dataset location in `configs/config.yaml` or create a local `configs/config.local.yaml`.

## Training Pipeline

Run the following commands from the repository root:

```bash
python -m scripts.inspect_dataset
python -m scripts.extract_features
python -m scripts.prepare_splits
python -m scripts.train_spectral
python -m scripts.optimize_bands
python -m scripts.train_rgb
python -m scripts.optimize_fusion
```

## Evaluation

```bash
python -m scripts.evaluate_spectral
python -m scripts.evaluate_rgb
python -m scripts.evaluate_fusion
```

Experimental summaries and analytical plots are saved in `results/` and `assets/`.

## Inference

Three inference modes are supported.

### RGB-only

```bash
python -m scripts.predict --mode rgb --rgb data/demo/rgb.png
```

### Spectral-only

```bash
python -m scripts.predict --mode spectral --spectrum data/demo/spectrum.npy
```

### Multimodal RGB–HSI

```bash
python -m scripts.predict --mode fusion --rgb data/demo/rgb.png --hsi data/demo/hsi.tif
```

Generate local demonstration inputs using:

```bash
python -m scripts.prepare_demo
python -m scripts.prepare_spectrum_demo
```

Model artifacts must be generated before running inference.

## Automated Testing

```bash
python -m pytest -v
```

| Test Category | Passed |
|---|---:|
| Evaluation metrics | 7 |
| Spectral preprocessing | 7 |
| Multimodal fusion | 9 |
| U-Net architecture | 5 |
| Inference integration | 4 |
| **Total** | **32** |

GitHub Actions is configured to run 28 dataset-independent unit tests automatically.

## Applications

- Intelligent waste sorting
- Industrial computer vision
- Material recognition
- Multispectral and hyperspectral imaging
- Resource-aware AI
- Edge-oriented machine learning
- Circular economy and recycling technologies

## Limitations and Future Work

- Spectral classification benchmarks use ground-truth material regions.
- RGB–HSI spatial misalignment can affect region-level classification.
- Fusion refines existing foreground labels but cannot recover undetected regions.
- Rare material categories remain challenging.
- SVM decision margins are not calibrated probabilities.
- Band selection reduces classifier input dimensionality, but the current implementation still reads the full hyperspectral cube.
- CPU processing benchmarks exclude some input/output operations and do not represent complete industrial system latency.
- Dedicated embedded hardware and industrial deployment have not yet been evaluated.
- Further independent evaluation is required to assess generalization beyond the development dataset.

## Documentation

- [Dataset setup and attribution](data/README.md)
- [Model artifacts](models/README.md)
- [System architecture](docs/architecture.md)
- [Experimental methodology](docs/experiments.md)
- [Limitations](docs/limitations.md)

## Technologies

Python · PyTorch · Scikit-learn · NumPy · Pandas · SciPy · Matplotlib · Hyperspectral Imaging · Semantic Segmentation · Feature Selection · Sensor Fusion · Pytest · GitHub Actions

## Acknowledgements

This project uses the SpectralWaste dataset. Credit for the original images, hyperspectral measurements, and annotations belongs to the original dataset authors.

Dataset source: https://huggingface.co/datasets/Voxel51/SpectralWaste-Segmentation

The dataset is not redistributed with this repository.

## Author

**Maedeh Daryanavard Chounchenani**

Computer Vision & AI Engineer | Applied R&D

[LinkedIn](https://linkedin.com/in/maedeh-daryanavard-chounchenani-810981136/)

## License

See [LICENSE](LICENSE) for the software license. Third-party datasets remain subject to their respective licenses.
