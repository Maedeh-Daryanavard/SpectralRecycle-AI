
"""Smoke test for RGB-guided spectral fusion."""

import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.rgb_dataset import RGBSegmentationDataset

from src.rgb_unet import LightweightUNet

from src.segmentation_training import get_device

from src.multimodal_fusion import RegionSpectralFusion

from src.evaluation import SegmentationMetrics

from src.visualization import colorize_mask


@torch.inference_mode()
def main():

    config = load_config()

    create_output_directories(config)

    settings = config["segmentation"]

    device = get_device(
        settings["device"]
    )

    models_dir = resolve_path(
        config["paths"]["models"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    dataset = RGBSegmentationDataset(
        config,
        split="validation",
        augment=False
    )

    checkpoint = torch.load(
        models_dir / "best_rgb_unet.pt",
        map_location=device,
        weights_only=True
    )

    model = LightweightUNet(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    num_bands = config["fusion"]["selected_bands"]

    spectral_artifact = joblib.load(
        models_dir
        / f"spectral_svm_{num_bands}_bands.joblib"
    )

    fusion = RegionSpectralFusion(
        spectral_artifact,
        config
    )

    rgb_metrics = SegmentationMetrics(
        num_classes=settings["num_classes"]
    )

    fusion_metrics = SegmentationMetrics(
        num_classes=settings["num_classes"]
    )

    rng = np.random.default_rng(
        config["project"]["seed"]
    )

    indices = rng.choice(
        len(dataset),
        size=min(5, len(dataset)),
        replace=False
    )

    records = []

    fig, axes = plt.subplots(
        len(indices),
        5,
        figsize=(17, 3.5 * len(indices)),
        squeeze=False
    )

    titles = [
        "RGB Input",
        "RGB Ground Truth",
        "RGB Prediction",
        "Spectral Refinement",
        "Changed Pixels"
    ]

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - FUSION INSPECTION")
    print("=" * 60)

    print("Device:", device)
    print("Split: validation")
    print("Images:", len(indices))
    print("Spectral bands:", num_bands)

    print(
        "Selected band indices:",
        fusion.band_indices.tolist()
    )

    for row, index in enumerate(indices):

        index = int(index)

        image, target = dataset[index]

        sample_id = dataset.get_sample_id(
            index
        )

        cube = dataset.dataset.load_cube(
            sample_id
        )

        outputs = model(
            image.unsqueeze(0).to(device)
        )

        rgb_prediction = (
            outputs.argmax(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        refined_mask, region_records = fusion.refine(
            rgb_prediction,
            cube,
            erosion_iterations=2,
            min_margin=0.5
        )

        target = target.numpy()

        rgb_metrics.update(
            rgb_prediction,
            target
        )

        fusion_metrics.update(
            refined_mask,
            target
        )

        changed = (
            refined_mask != rgb_prediction
        )

        # The fusion must preserve the foreground geometry.
        assert np.array_equal(
            refined_mask != 0,
            rgb_prediction != 0
        )

        num_changed_regions = sum(
            record["changed"]
            for record in region_records
        )

        print("\nSample:", sample_id)

        print(
            "Candidate regions:",
            len(region_records)
        )

        print(
            "Changed regions:",
            num_changed_regions
        )

        print(
            "Changed pixels:",
            int(changed.sum())
        )

        for record in region_records:

            records.append({
                "sample_id": sample_id,
                **record
            })

        change_map = np.zeros(
            (*changed.shape, 3),
            dtype=np.uint8
        )

        change_map[changed] = [
            255, 180, 0
        ]

        panels = [
            image.permute(1, 2, 0).numpy(),
            colorize_mask(target),
            colorize_mask(rgb_prediction),
            colorize_mask(refined_mask),
            change_map
        ]

        for col, panel in enumerate(panels):

            axes[row, col].imshow(panel)

            axes[row, col].axis("off")

            if row == 0:

                axes[row, col].set_title(
                    titles[col]
                )

    rgb_scores = rgb_metrics.compute()

    fusion_scores = fusion_metrics.compute()

    print("\n" + "=" * 60)
    print("PRELIMINARY VALIDATION COMPARISON")
    print("=" * 60)

    comparison = pd.DataFrame([
        {
            "method": "RGB-only",
            "pixel_accuracy": rgb_scores[
                "pixel_accuracy"
            ],
            "foreground_miou": rgb_scores[
                "foreground_miou"
            ],
            "foreground_dice": rgb_scores[
                "foreground_dice"
            ]
        },
        {
            "method": "RGB-HSI Fusion",
            "pixel_accuracy": fusion_scores[
                "pixel_accuracy"
            ],
            "foreground_miou": fusion_scores[
                "foreground_miou"
            ],
            "foreground_dice": fusion_scores[
                "foreground_dice"
            ]
        }
    ])

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    if records:

        region_df = pd.DataFrame(records)

        print("\nRegion decision distribution:")

        print(
            region_df["status"].value_counts()
        )

        region_df.to_csv(
            results_dir / "fusion_regions_preview.csv",
            index=False
        )

    comparison.to_csv(
        results_dir / "fusion_comparison_preview.csv",
        index=False
    )

    fig.suptitle(
        "RGB-guided Hyperspectral Material Refinement",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        assets_dir / "fusion_examples_preview.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nFusion inspection completed successfully!")
    print("No test images used.")


if __name__ == "__main__":
    main()
