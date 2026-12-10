
"""Final evaluation of RGB-HSI material segmentation fusion."""

import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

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
from src.visualization import (
    colorize_mask,
    plot_confusion_matrix
)


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize()


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            k: make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [
            make_json_safe(v)
            for v in value
        ]

    if isinstance(value, float):
        if not np.isfinite(value):
            return None

    return value


@torch.inference_mode()
def main():

    config = load_config()

    create_output_directories(config)

    settings = config["segmentation"]
    fusion_settings = config["fusion"]

    device = get_device(settings["device"])

    models_dir = resolve_path(
        config["paths"]["models"]
    )

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    # Load parameters selected using validation only.
    with (
        results_dir / "fusion_selection_metadata.json"
    ).open("r", encoding="utf-8") as file:

        selection = json.load(file)

    if selection["selection_split"] != "validation":
        raise ValueError("Invalid fusion selection split.")

    if selection["selected_method"] != "rgb_hsi_fusion":
        raise RuntimeError(
            "Fusion was not selected during validation."
        )

    best_erosion = selection["best_erosion"]
    best_margin = selection["best_margin"]

    num_bands = fusion_settings["selected_bands"]

    if selection["spectral_bands"] != num_bands:
        raise ValueError("Spectral band count mismatch.")

    dataset = RGBSegmentationDataset(
        config,
        split="test",
        augment=False
    )

    checkpoint_path = (
        models_dir / "best_rgb_unet.pt"
    )

    spectral_path = (
        models_dir
        / f"spectral_svm_{num_bands}_bands.joblib"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["image_size"] != settings["image_size"]:
        raise ValueError("Image size mismatch.")

    model = LightweightUNet(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    spectral_artifact = joblib.load(
        spectral_path
    )

    fusion = RegionSpectralFusion(
        spectral_artifact,
        config
    )

    num_classes = settings["num_classes"]

    class_names = [
        dataset.dataset.id_to_name[i]
        for i in range(num_classes)
    ]

    methods = [
        "RGB-only",
        "Direct Fusion",
        "Optimized Fusion"
    ]

    metrics = {
        method: SegmentationMetrics(
            num_classes=num_classes
        )
        for method in methods
    }

    timing = {
        "rgb": [],
        "direct": [],
        "optimized": [],
        "hsi_loading": []
    }

    statistics = {
        "Direct Fusion": {
            "changed_regions": 0,
            "changed_pixels": 0
        },
        "Optimized Fusion": {
            "changed_regions": 0,
            "changed_pixels": 0
        }
    }

    region_records = []
    image_records = []
    examples = []

    rng = np.random.default_rng(
        config["project"]["seed"]
    )

    example_indices = set(
        rng.choice(
            len(dataset),
            size=min(4, len(dataset)),
            replace=False
        ).tolist()
    )

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - FINAL FUSION EVALUATION")
    print("=" * 60)

    print("Device:", device)
    print("Test images:", len(dataset))

    print(
        "Test sequences:",
        dataset.metadata["sequence_id"].nunique()
    )

    print("Spectral bands:", num_bands)
    print("Selected erosion:", best_erosion)
    print("Selected margin:", best_margin)

    # Warm up the RGB model and both fusion paths.
    warmup_image, _ = dataset[0]

    warmup_cube = dataset.dataset.load_cube(
        dataset.get_sample_id(0)
    )

    warmup_image = (
        warmup_image.unsqueeze(0).to(device)
    )

    for _ in range(5):

        warmup_prediction = (
            model(warmup_image)
            .argmax(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        fusion.refine(
            warmup_prediction,
            warmup_cube,
            erosion_iterations=0,
            min_margin=0.0
        )

        fusion.refine(
            warmup_prediction,
            warmup_cube,
            erosion_iterations=best_erosion,
            min_margin=best_margin
        )

    synchronize(device)

    del warmup_cube

    for index in tqdm(
        range(len(dataset)),
        desc="Evaluating multimodal fusion"
    ):

        image, target = dataset[index]

        target = target.numpy()

        sample_id = dataset.get_sample_id(index)

        image_tensor = image.unsqueeze(0).to(device)

        # RGB forward pass and prediction transfer.
        synchronize(device)

        start = time.perf_counter()

        rgb_prediction = (
            model(image_tensor)
            .argmax(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        synchronize(device)

        rgb_seconds = (
            time.perf_counter() - start
        )

        timing["rgb"].append(rgb_seconds)

        # Measure HSI file loading separately.
        start = time.perf_counter()

        cube = dataset.dataset.load_cube(
            sample_id
        )

        hsi_loading_seconds = (
            time.perf_counter() - start
        )

        timing["hsi_loading"].append(
            hsi_loading_seconds
        )

        # Direct fusion baseline.
        start = time.perf_counter()

        direct_mask, direct_records = fusion.refine(
            rgb_prediction,
            cube,
            erosion_iterations=0,
            min_margin=0.0
        )

        direct_seconds = (
            time.perf_counter() - start
        )

        timing["direct"].append(
            rgb_seconds + direct_seconds
        )

        # Optimized fusion.
        start = time.perf_counter()

        optimized_mask, optimized_records = (
            fusion.refine(
                rgb_prediction,
                cube,
                erosion_iterations=best_erosion,
                min_margin=best_margin
            )
        )

        optimized_seconds = (
            time.perf_counter() - start
        )

        timing["optimized"].append(
            rgb_seconds + optimized_seconds
        )

        predictions = {
            "RGB-only": rgb_prediction,
            "Direct Fusion": direct_mask,
            "Optimized Fusion": optimized_mask
        }

        for method, prediction in predictions.items():

            metrics[method].update(
                prediction,
                target
            )

        for method, prediction, records in [
            (
                "Direct Fusion",
                direct_mask,
                direct_records
            ),
            (
                "Optimized Fusion",
                optimized_mask,
                optimized_records
            )
        ]:

            if not np.array_equal(
                prediction != 0,
                rgb_prediction != 0
            ):

                raise RuntimeError(
                    "Foreground geometry changed."
                )

            statistics[method]["changed_regions"] += (
                sum(r["changed"] for r in records)
            )

            statistics[method]["changed_pixels"] += (
                int(np.count_nonzero(
                    prediction != rgb_prediction
                ))
            )

            for record in records:

                region_records.append({
                    "sample_id": sample_id,
                    "method": method,
                    **record
                })

        changed = optimized_mask != rgb_prediction

        corrected_pixels = int(
            np.count_nonzero(
                changed
                & (rgb_prediction != target)
                & (optimized_mask == target)
            )
        )

        damaged_pixels = int(
            np.count_nonzero(
                changed
                & (rgb_prediction == target)
                & (optimized_mask != target)
            )
        )

        image_records.append({
            "sample_id": sample_id,

            "changed_pixels": int(changed.sum()),

            "corrected_pixels": corrected_pixels,

            "damaged_pixels": damaged_pixels,

            "rgb_latency_ms": rgb_seconds * 1000,

            "direct_latency_ms": (
                rgb_seconds + direct_seconds
            ) * 1000,

            "optimized_latency_ms": (
                rgb_seconds + optimized_seconds
            ) * 1000,

            "hsi_loading_ms": (
                hsi_loading_seconds * 1000
            )
        })

        if index in example_indices:

            examples.append({
                "image": image.permute(
                    1, 2, 0
                ).numpy(),

                "target": target,

                "rgb": rgb_prediction,

                "direct": direct_mask,

                "optimized": optimized_mask
            })

    # Aggregate performance.
    all_scores = {
        method: metrics[method].compute()
        for method in methods
    }

    baseline = all_scores["RGB-only"]

    comparison_records = []

    timing_keys = {
        "RGB-only": "rgb",
        "Direct Fusion": "direct",
        "Optimized Fusion": "optimized"
    }

    for method in methods:

        scores = all_scores[method]

        durations = np.asarray(
            timing[timing_keys[method]]
        )

        median_seconds = float(
            np.median(durations)
        )

        comparison_records.append({
            "method": method,

            "pixel_accuracy": scores[
                "pixel_accuracy"
            ],

            "miou": scores["miou"],

            "foreground_miou": scores[
                "foreground_miou"
            ],

            "foreground_dice": scores[
                "foreground_dice"
            ],

            "miou_improvement": (
                scores["foreground_miou"]
                - baseline["foreground_miou"]
            ),

            "median_latency_ms": (
                median_seconds * 1000
            ),

            "mean_latency_ms": float(
                durations.mean() * 1000
            ),

            "fps": 1.0 / median_seconds,

            **statistics.get(
                method,
                {
                    "changed_regions": 0,
                    "changed_pixels": 0
                }
            )
        })

    comparison = pd.DataFrame(
        comparison_records
    )

    print("\nFinal test comparison:")

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    comparison.to_csv(
        results_dir / "fusion_test_comparison.csv",
        index=False
    )

    # Per-class evaluation.
    per_class = pd.DataFrame({
        "class_id": range(num_classes),
        "class_name": class_names
    })

    for method, prefix in [
        ("RGB-only", "rgb"),
        ("Direct Fusion", "direct"),
        ("Optimized Fusion", "optimized")
    ]:

        per_class[f"{prefix}_iou"] = (
            all_scores[method]["per_class_iou"]
        )

        per_class[f"{prefix}_dice"] = (
            all_scores[method]["per_class_dice"]
        )

    per_class["iou_improvement"] = (
        per_class["optimized_iou"]
        - per_class["rgb_iou"]
    )

    per_class["test_pixel_support"] = (
        metrics["RGB-only"]
        .confusion_matrix.sum(axis=1)
    )

    print("\nPer-class IoU comparison:")

    print(
        per_class[[
            "class_name",
            "rgb_iou",
            "direct_iou",
            "optimized_iou",
            "iou_improvement",
            "test_pixel_support"
        ]].round(4).to_string(index=False)
    )

    per_class.to_csv(
        results_dir / "fusion_test_per_class.csv",
        index=False
    )

    # Error correction analysis.
    image_df = pd.DataFrame(image_records)

    image_df.to_csv(
        results_dir / "fusion_test_image_details.csv",
        index=False
    )

    pd.DataFrame(region_records).to_csv(
        results_dir / "fusion_test_region_details.csv",
        index=False
    )

    corrected = int(
        image_df["corrected_pixels"].sum()
    )

    damaged = int(
        image_df["damaged_pixels"].sum()
    )

    changed = int(
        image_df["changed_pixels"].sum()
    )

    unchanged_errors = (
        changed - corrected - damaged
    )

    print("\nOptimized fusion error analysis:")

    print("Changed pixels:", changed)
    print("Corrected pixels:", corrected)
    print("Damaged pixels:", damaged)

    print(
        "Changed but still incorrect:",
        unchanged_errors
    )

    print(
        "Net corrected pixels:",
        corrected - damaged
    )

    # Computational performance.
    combined_size_mib = (
        checkpoint_path.stat().st_size
        + spectral_path.stat().st_size
    ) / (1024 ** 2)

    median_hsi_loading_ms = float(
        np.median(timing["hsi_loading"]) * 1000
    )

    print("\nComputational performance:")

    print(
        "Combined model size (MiB):",
        round(combined_size_mib, 4)
    )

    print(
        "Median HSI loading time (ms):",
        round(median_hsi_loading_ms, 4)
    )

    # Save confusion matrices.
    for method, prefix in [
        ("RGB-only", "rgb"),
        ("Direct Fusion", "direct"),
        ("Optimized Fusion", "optimized")
    ]:

        cm = metrics[method].confusion_matrix

        pd.DataFrame(
            cm,
            index=class_names,
            columns=class_names
        ).to_csv(
            results_dir
            / f"fusion_test_{prefix}_confusion.csv"
        )

        row_sums = cm.sum(
            axis=1,
            keepdims=True
        )

        normalized = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(
                cm,
                dtype=np.float64
            ),
            where=row_sums > 0
        )

        plot_confusion_matrix(
            normalized,
            class_names,
            assets_dir
            / f"fusion_test_{prefix}_confusion.png",
            title=f"{method} - Test Confusion Matrix"
        )

    # Plot overall test comparison.
    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(methods))
    width = 0.24

    for i, metric in enumerate([
        "pixel_accuracy",
        "foreground_miou",
        "foreground_dice"
    ]):

        bars = ax.bar(
            x + (i - 1) * width,
            comparison[metric],
            width,
            label=metric.replace("_", " ").title()
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Final RGB-HSI Test Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        assets_dir / "fusion_test_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Plot foreground class IoU.
    foreground = per_class[
        per_class["class_id"] != 0
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(foreground))
    width = 0.25

    for i, (column, name) in enumerate([
        ("rgb_iou", "RGB-only"),
        ("direct_iou", "Direct Fusion"),
        ("optimized_iou", "Optimized Fusion")
    ]):

        bars = ax.bar(
            x + (i - 1) * width,
            foreground[column],
            width,
            label=name
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=2,
            fontsize=8
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        foreground["class_name"]
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU")
    ax.set_title("Material-wise Test Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        assets_dir / "fusion_test_per_class.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Visualize random test examples.
    fig, axes = plt.subplots(
        len(examples),
        6,
        figsize=(20, 3.4 * len(examples)),
        squeeze=False
    )

    titles = [
        "RGB Input",
        "Ground Truth",
        "RGB-only",
        "Direct Fusion",
        "Optimized Fusion",
        "Correction Map"
    ]

    for row, example in enumerate(examples):

        target = example["target"]
        rgb = example["rgb"]
        optimized = example["optimized"]

        changed_mask = optimized != rgb

        corrected_mask = (
            changed_mask
            & (rgb != target)
            & (optimized == target)
        )

        damaged_mask = (
            changed_mask
            & (rgb == target)
            & (optimized != target)
        )

        correction_map = np.zeros(
            (*target.shape, 3),
            dtype=np.uint8
        )

        correction_map[changed_mask] = [
            255, 180, 0
        ]

        correction_map[corrected_mask] = [
            34, 197, 94
        ]

        correction_map[damaged_mask] = [
            239, 68, 68
        ]

        panels = [
            example["image"],
            colorize_mask(target),
            colorize_mask(rgb),
            colorize_mask(example["direct"]),
            colorize_mask(optimized),
            correction_map
        ]

        for col, panel in enumerate(panels):

            axes[row, col].imshow(panel)
            axes[row, col].axis("off")

            if row == 0:
                axes[row, col].set_title(
                    titles[col]
                )

    from matplotlib.patches import Patch

    legend = [
        Patch(
            color="#22c55e",
            label="Corrected pixel"
        ),
        Patch(
            color="#ef4444",
            label="Damaged pixel"
        ),
        Patch(
            color="#ffb400",
            label="Changed but still incorrect"
        )
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        frameon=False
    )

    fig.suptitle(
        "SpectralRecycle AI - Multimodal Refinement",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.96]
    )

    fig.savefig(
        assets_dir / "fusion_test_examples.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save final experiment metadata.
    optimized_scores = all_scores[
        "Optimized Fusion"
    ]

    improvement = (
        optimized_scores["foreground_miou"]
        - baseline["foreground_miou"]
    )

    relative_improvement = (
        improvement
        / baseline["foreground_miou"]
        * 100
    )

    summary = {
        "test_images": len(dataset),

        "test_sequences": int(
            dataset.metadata["sequence_id"].nunique()
        ),

        "device": str(device),

        "spectral_bands": num_bands,

        "selected_band_indices": (
            fusion.band_indices.tolist()
        ),

        "erosion": best_erosion,

        "margin": best_margin,

        "selection_split": "validation",

        "results": all_scores,

        "comparison": comparison.to_dict(
            orient="records"
        ),

        "absolute_miou_improvement": improvement,

        "relative_miou_improvement_percent": (
            relative_improvement
        ),

        "combined_model_size_mib": combined_size_mib,

        "median_hsi_loading_ms": (
            median_hsi_loading_ms
        ),

        "corrected_pixels": corrected,

        "damaged_pixels": damaged,

        "changed_but_incorrect_pixels": (
            unchanged_errors
        ),

        "net_corrected_pixels": (
            corrected - damaged
        ),

        "test_evaluated": True
    }

    with (
        results_dir / "fusion_test_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            make_json_safe(summary),
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("FINAL FUSION SUMMARY")
    print("=" * 60)

    print(
        "Absolute foreground mIoU improvement:",
        round(improvement, 4)
    )

    print(
        "Relative foreground mIoU improvement (%):",
        round(relative_improvement, 2)
    )

    print("\nFinal fusion evaluation completed successfully!")


if __name__ == "__main__":
    main()
