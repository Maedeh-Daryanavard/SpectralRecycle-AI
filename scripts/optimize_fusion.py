
"""Optimize RGB-HSI fusion using validation images only."""

import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm.auto import tqdm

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


@torch.inference_mode()
def main():

    config = load_config()

    create_output_directories(config)

    settings = config["segmentation"]
    fusion_settings = config["fusion"]

    device = get_device(settings["device"])

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    models_dir = resolve_path(
        config["paths"]["models"]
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

    num_bands = fusion_settings["selected_bands"]

    spectral_artifact = joblib.load(
        models_dir
        / f"spectral_svm_{num_bands}_bands.joblib"
    )

    fusion = RegionSpectralFusion(
        spectral_artifact,
        config
    )

    num_classes = settings["num_classes"]

    erosions = fusion_settings["erosion_candidates"]

    margins = fusion_settings["margin_candidates"]

    combinations = [
        (erosion, margin)
        for erosion in erosions
        for margin in margins
    ]

    baseline_metrics = SegmentationMetrics(
        num_classes=num_classes
    )

    fusion_metrics = {
        key: SegmentationMetrics(
            num_classes=num_classes
        )
        for key in combinations
    }

    statistics = {
        key: {
            "changed_regions": 0,
            "changed_pixels": 0
        }
        for key in combinations
    }

    margin_records = []

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - FUSION OPTIMIZATION")
    print("=" * 60)

    print("Device:", device)
    print("Validation images:", len(dataset))
    print("Spectral bands:", num_bands)
    print("Erosion candidates:", erosions)
    print("Margin candidates:", margins)
    print("Configurations:", len(combinations))

    start = time.perf_counter()

    for index in tqdm(
        range(len(dataset)),
        desc="Optimizing fusion"
    ):

        image, target = dataset[index]

        target = target.numpy()

        sample_id = dataset.get_sample_id(index)

        outputs = model(
            image.unsqueeze(0).to(device)
        )

        rgb_prediction = (
            outputs.argmax(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        baseline_metrics.update(
            rgb_prediction,
            target
        )

        raw_cube = dataset.dataset.load_cube(
            sample_id
        )

        cube = fusion.prepare_cube(raw_cube)

        del raw_cube

        if cube.shape[:2] != rgb_prediction.shape:
            raise ValueError(
                f"Spatial shape mismatch: {sample_id}"
            )

        regions = fusion.extract_regions(
            rgb_prediction
        )

        for erosion in erosions:

            spectral_predictions = []

            for region in regions:

                spectrum, core_pixels = (
                    fusion.extract_region_spectrum(
                        cube,
                        region["region_mask"],
                        erosion
                    )
                )

                if spectrum is None:
                    continue

                spectral_class, margin = (
                    fusion.predict_spectrum(
                        spectrum
                    )
                )

                if spectral_class == region["rgb_class"]:
                    continue

                spectral_predictions.append({
                    "region_mask": region["region_mask"],
                    "rgb_class": region["rgb_class"],
                    "spectral_class": spectral_class,
                    "margin": margin
                })

                margin_records.append({
                    "sample_id": sample_id,
                    "erosion": erosion,
                    "rgb_class": region["rgb_class"],
                    "spectral_class": spectral_class,
                    "region_pixels": region["num_pixels"],
                    "core_pixels": core_pixels,
                    "decision_margin": margin
                })

            for threshold in margins:

                key = (erosion, threshold)

                refined_mask = rgb_prediction.copy()

                changed_regions = 0

                for region in spectral_predictions:

                    if region["margin"] >= threshold:

                        refined_mask[
                            region["region_mask"]
                        ] = region["spectral_class"]

                        changed_regions += 1

                if not np.array_equal(
                    refined_mask != 0,
                    rgb_prediction != 0
                ):
                    raise RuntimeError(
                        "Foreground geometry changed."
                    )

                fusion_metrics[key].update(
                    refined_mask,
                    target
                )

                statistics[key]["changed_regions"] += (
                    changed_regions
                )

                statistics[key]["changed_pixels"] += int(
                    np.count_nonzero(
                        refined_mask != rgb_prediction
                    )
                )

    baseline_scores = baseline_metrics.compute()

    records = []

    for key in combinations:

        erosion, margin = key

        scores = fusion_metrics[key].compute()

        records.append({
            "erosion": erosion,
            "margin": margin,

            "pixel_accuracy": scores[
                "pixel_accuracy"
            ],

            "foreground_miou": scores[
                "foreground_miou"
            ],

            "foreground_dice": scores[
                "foreground_dice"
            ],

            "miou_improvement": (
                scores["foreground_miou"]
                - baseline_scores["foreground_miou"]
            ),

            **statistics[key]
        })

    results = pd.DataFrame(records)

    results = results.sort_values(
        [
            "foreground_miou",
            "changed_pixels"
        ],
        ascending=[False, True]
    ).reset_index(drop=True)

    results.to_csv(
        results_dir / "fusion_optimization_results.csv",
        index=False
    )

    margin_df = pd.DataFrame(
        margin_records,
        columns=[
            "sample_id",
            "erosion",
            "rgb_class",
            "spectral_class",
            "region_pixels",
            "core_pixels",
            "decision_margin"
        ]
    )

    margin_df.to_csv(
        results_dir / "fusion_decision_margins.csv",
        index=False
    )

    print("\nRGB-only validation baseline:")

    for name in [
        "pixel_accuracy",
        "foreground_miou",
        "foreground_dice"
    ]:

        print(
            f"{name:22s}: "
            f"{baseline_scores[name]:.4f}"
        )

    print("\nTop 10 fusion configurations:")

    print(
        results.head(10)
        .round(4)
        .to_string(index=False)
    )

    best = results.iloc[0]

    print("\nBest fusion configuration:")

    print("Erosion:", int(best["erosion"]))
    print("Margin:", float(best["margin"]))

    print(
        "Foreground mIoU:",
        round(float(best["foreground_miou"]), 4)
    )

    print(
        "mIoU improvement:",
        round(float(best["miou_improvement"]), 4)
    )

    if not margin_df.empty:

        print("\nDecision margin distribution:")

        print(
            margin_df["decision_margin"]
            .describe()
            .round(4)
        )

        print("\nMargin distribution by erosion:")

        print(
            margin_df.groupby("erosion")[
                "decision_margin"
            ]
            .describe()
            .round(4)
        )

    # Select RGB-only if fusion does not improve mIoU.
    fusion_improved = bool(
        best["foreground_miou"]
        > baseline_scores["foreground_miou"] + 1e-8
    )

    selected_method = (
        "rgb_hsi_fusion"
        if fusion_improved
        else "rgb_only"
    )

    metadata = {
        "selection_split": "validation",
        "validation_images": len(dataset),
        "spectral_bands": num_bands,

        "baseline_foreground_miou": float(
            baseline_scores["foreground_miou"]
        ),

        "best_fusion_foreground_miou": float(
            best["foreground_miou"]
        ),

        "best_erosion": int(best["erosion"]),

        "best_margin": float(best["margin"]),

        "miou_improvement": float(
            best["miou_improvement"]
        ),

        "fusion_improved": fusion_improved,

        "selected_method": selected_method,

        "test_evaluated": False
    }

    with (
        results_dir / "fusion_selection_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # Visualize absolute validation mIoU.
    heatmap = results.pivot(
        index="erosion",
        columns="margin",
        values="foreground_miou"
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".4f",
        cmap="RdYlGn",
        center=baseline_scores["foreground_miou"],
        ax=ax
    )

    ax.set_title(
        "Fusion Validation Foreground mIoU\n"
        f"RGB-only baseline: "
        f"{baseline_scores['foreground_miou']:.4f}"
    )

    ax.set_xlabel("SVM decision margin")
    ax.set_ylabel("Erosion iterations")

    fig.tight_layout()

    fig.savefig(
        assets_dir / "fusion_optimization_heatmap.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Visualize the number of changed pixels.
    changes = results.pivot(
        index="erosion",
        columns="margin",
        values="changed_pixels"
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    sns.heatmap(
        changes,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        ax=ax
    )

    ax.set_title(
        "Fusion Pixel Overrides"
    )

    ax.set_xlabel("SVM decision margin")
    ax.set_ylabel("Erosion iterations")

    fig.tight_layout()

    fig.savefig(
        assets_dir / "fusion_override_heatmap.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("FUSION OPTIMIZATION SUMMARY")
    print("=" * 60)

    print("Selected method:", selected_method)
    print("Fusion improved:", fusion_improved)

    print(
        "Execution time (seconds):",
        round(elapsed, 2)
    )

    print("\nFusion optimization completed successfully!")
    print("Test set not used for parameter selection.")


if __name__ == "__main__":
    main()
