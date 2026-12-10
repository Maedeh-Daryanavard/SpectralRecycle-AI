
"""Inspect spatial correspondence between RGB and HSI modalities."""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm.auto import tqdm

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.dataset import SpectralWasteDataset

from src.rgb_dataset import load_sequence_assignments

from src.preprocessing import cube_to_hwc

from src.visualization import colorize_mask


def calculate_iou(mask_a, mask_b):

    intersection = np.logical_and(
        mask_a, mask_b
    ).sum()

    union = np.logical_or(
        mask_a, mask_b
    ).sum()

    if union == 0:
        return np.nan

    return float(intersection / union)


def normalize_band(band):

    band = band.astype(np.float32)

    lower, upper = np.percentile(
        band, [2, 98]
    )

    if upper <= lower:
        return np.zeros_like(band)

    return np.clip(
        (band - lower) / (upper - lower),
        0,
        1
    )


def create_pseudo_rgb(cube):

    # Illustrative false-color HSI visualization.
    # These are band indices, not calibrated RGB wavelengths.

    indices = [150, 100, 50]

    channels = [
        normalize_band(cube[:, :, index])
        for index in indices
    ]

    return np.stack(channels, axis=-1)


def plot_alignment_examples(examples, output_path):

    fig, axes = plt.subplots(
        len(examples),
        5,
        figsize=(17, 3.5 * len(examples)),
        squeeze=False
    )

    titles = [
        "RGB Image",
        "HSI False Color",
        "RGB Annotation",
        "HSI Annotation",
        "Mask Disagreement"
    ]

    for row, example in enumerate(examples):

        panels = [
            example["rgb"],
            example["hsi"],
            colorize_mask(example["rgb_mask"]),
            colorize_mask(example["hsi_mask"]),
            example["disagreement"]
        ]

        for col, panel in enumerate(panels):

            axes[row, col].imshow(panel)
            axes[row, col].axis("off")

            if row == 0:
                axes[row, col].set_title(titles[col])

        axes[row, 4].set_title(
            f"Disagreement\n"
            f"FG IoU: {example['foreground_iou']:.3f}"
        )

    fig.suptitle(
        "RGB-HSI Spatial Correspondence Inspection",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Inspect RGB-HSI spatial alignment."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive.")

    config = load_config(args.config)

    create_output_directories(config)

    dataset = SpectralWasteDataset(config)

    sequence_assignments = load_sequence_assignments(
        config
    )

    metadata = dataset.get_rgb_dataframe()

    metadata["group_split"] = (
        metadata["sequence_id"]
        .map(sequence_assignments)
    )

    # Do not use the test set for fusion design.
    metadata = metadata[
        metadata["group_split"].isin(
            ["train", "validation"]
        )
    ].reset_index(drop=True)

    if args.max_images is not None:

        metadata = metadata.sample(
            n=min(args.max_images, len(metadata)),
            random_state=config["project"]["seed"]
        ).reset_index(drop=True)

    num_classes = config["dataset"]["num_classes"]

    class_names = dataset.id_to_name

    records = []
    errors = []

    class_intersections = np.zeros(
        num_classes,
        dtype=np.int64
    )

    class_unions = np.zeros(
        num_classes,
        dtype=np.int64
    )

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - RGB-HSI ALIGNMENT")
    print("=" * 60)

    print("Images to inspect:", len(metadata))
    print("Splits: train and validation only")

    for row in tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Checking mask correspondence"
    ):

        sample_id = row.sample_id

        try:

            rgb_mask = dataset.load_mask(
                sample_id,
                modality="rgb"
            )

            hsi_mask = dataset.load_mask(
                sample_id,
                modality="hsi"
            )

            if rgb_mask.shape != hsi_mask.shape:

                raise ValueError(
                    f"Mask shape mismatch: "
                    f"{rgb_mask.shape} vs {hsi_mask.shape}"
                )

            if (
                rgb_mask.min() < 0
                or hsi_mask.min() < 0
                or rgb_mask.max() >= num_classes
                or hsi_mask.max() >= num_classes
            ):
                raise ValueError("Invalid mask labels.")

            agreement = float(
                np.mean(rgb_mask == hsi_mask)
            )

            foreground_iou = calculate_iou(
                rgb_mask != 0,
                hsi_mask != 0
            )

            record = {
                "sample_id": sample_id,
                "split": row.group_split,
                "pixel_agreement": agreement,
                "foreground_iou": foreground_iou
            }

            for class_id in range(num_classes):

                rgb_class = rgb_mask == class_id
                hsi_class = hsi_mask == class_id

                class_intersections[class_id] += (
                    np.logical_and(
                        rgb_class, hsi_class
                    ).sum()
                )

                class_unions[class_id] += (
                    np.logical_or(
                        rgb_class, hsi_class
                    ).sum()
                )

                record[f"iou_{class_id}"] = (
                    calculate_iou(
                        rgb_class,
                        hsi_class
                    )
                )

            records.append(record)

        except Exception as error:

            errors.append({
                "sample_id": sample_id,
                "error": str(error)
            })

    results = pd.DataFrame(records)

    if results.empty:
        raise RuntimeError(
            "No valid RGB-HSI mask pairs found."
        )

    print("\nValid image pairs:", len(results))
    print("Errors:", len(errors))

    print("\nPixel agreement:")

    print(
        results["pixel_agreement"]
        .describe()
        .round(4)
    )

    print("\nForeground IoU:")

    print(
        results["foreground_iou"]
        .describe()
        .round(4)
    )

    class_iou = np.divide(
        class_intersections,
        class_unions,
        out=np.full(num_classes, np.nan),
        where=class_unions > 0
    )

    class_table = pd.DataFrame({
        "class_id": range(num_classes),
        "class_name": [
            class_names[i]
            for i in range(num_classes)
        ],
        "alignment_iou": class_iou
    })

    print("\nPer-class mask correspondence:")

    print(
        class_table.round(4)
        .to_string(index=False)
    )

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    suffix = (
        "_preview"
        if args.max_images is not None
        else ""
    )

    results.to_csv(
        results_dir
        / f"rgb_hsi_alignment{suffix}.csv",
        index=False
    )

    class_table.to_csv(
        results_dir
        / f"rgb_hsi_alignment_per_class{suffix}.csv",
        index=False
    )

    pd.DataFrame(
        errors,
        columns=["sample_id", "error"]
    ).to_csv(
        results_dir
        / f"rgb_hsi_alignment_errors{suffix}.csv",
        index=False
    )

    # Visualize low, median and high foreground agreement.
    ranked = results.dropna(
        subset=["foreground_iou"]
    ).sort_values(
        "foreground_iou"
    ).reset_index(drop=True)

    examples = []

    if not ranked.empty:

        positions = sorted(set([
            0,
            len(ranked) // 2,
            len(ranked) - 1
        ]))

        for position in positions:

            row = ranked.iloc[position]

            sample_id = row["sample_id"]

            rgb, rgb_mask = dataset.load_rgb_sample(
                sample_id
            )

            cube, hsi_mask = dataset.load_spectral_sample(
                sample_id
            )

            cube = cube_to_hwc(
                cube,
                num_bands=dataset.num_bands
            )

            disagreement = np.zeros(
                (*rgb_mask.shape, 3),
                dtype=np.uint8
            )

            disagreement[
                rgb_mask != hsi_mask
            ] = [255, 60, 60]

            examples.append({
                "rgb": rgb,
                "hsi": create_pseudo_rgb(cube),
                "rgb_mask": rgb_mask,
                "hsi_mask": hsi_mask,
                "disagreement": disagreement,
                "foreground_iou": row["foreground_iou"]
            })

    if examples:

        plot_alignment_examples(
            examples,
            assets_dir
            / f"rgb_hsi_alignment{suffix}.png"
        )

    print("\nAlignment inspection completed!")
    print("Test set not used for fusion design.")


if __name__ == "__main__":
    main()
