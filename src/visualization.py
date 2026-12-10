
"""Visualization utilities for SpectralRecycle AI."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_band_importance(
    importance_df,
    output_path
):
    """Visualize spectral band importance."""

    df = importance_df.sort_values("band_index")

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        df["band_index"],
        df["rf_importance"],
        color="#087E8B",
        linewidth=1.5
    )

    ax.fill_between(
        df["band_index"],
        df["rf_importance"],
        alpha=0.15,
        color="#087E8B"
    )

    ax.set_xlabel("Spectral Band Index")
    ax.set_ylabel("Random Forest Importance")

    ax.set_title(
        "Spectral Band Importance Analysis"
    )

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_band_performance(
    summary_df,
    output_path
):
    """Visualize performance across spectral band counts."""

    df = summary_df.sort_values("num_bands")

    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = {
        "macro_f1": "Macro F1",
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Accuracy"
    }

    colors = [
        "#087E8B",
        "#2563EB",
        "#E09F3E"
    ]

    for (column, label), color in zip(
        metrics.items(),
        colors
    ):

        ax.plot(
            df["num_bands"],
            df[column],
            marker="o",
            linewidth=2,
            markersize=7,
            label=label,
            color=color
        )

    ax.set_xlabel("Number of Spectral Bands")
    ax.set_ylabel("Validation Performance")

    ax.set_title(
        "Spectral Band Reduction vs. Classification Performance"
    )

    ax.set_xticks(df["num_bands"])
    ax.set_ylim(0, 1)

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_selected_bands(
    importance_df,
    selected_indices,
    output_path
):
    """Highlight the selected spectral bands."""

    df = importance_df.sort_values("band_index")

    selected = df[
        df["band_index"].isin(selected_indices)
    ]

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        df["band_index"],
        df["rf_importance"],
        color="#94A3B8",
        linewidth=1.2,
        label="All bands"
    )

    ax.scatter(
        selected["band_index"],
        selected["rf_importance"],
        color="#087E8B",
        s=25,
        label=f"Selected {len(selected_indices)} bands",
        zorder=3
    )

    ax.set_xlabel("Spectral Band Index")
    ax.set_ylabel("Feature Importance")

    ax.set_title(
        "Selected Informative Spectral Bands"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_confusion_matrix(
    matrix,
    class_names,
    output_path,
    title="Classification Confusion Matrix"
):
    """Save a classification confusion matrix."""

    fig, ax = plt.subplots(figsize=(8, 7))

    fmt = (
        "d"
        if np.issubdtype(matrix.dtype, np.integer)
        else ".2f"
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_final_comparison(
    comparison_df,
    output_path
):
    """Compare baseline and optimized test performance."""

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1"
    ]

    labels = [
        "Accuracy",
        "Balanced Accuracy",
        "Macro F1"
    ]

    x = np.arange(len(metrics))

    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["#64748B", "#087E8B"]

    for i, (_, row) in enumerate(
        comparison_df.iterrows()
    ):

        values = [
            row[metric]
            for metric in metrics
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=f"{int(row['num_bands'])} bands",
            color=colors[i]
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel("Test Performance")
    ax.set_ylim(0, 1.08)

    ax.set_title(
        "Full-Spectrum vs. Optimized Spectral Classification"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_segmentation_history(
    history_df,
    output_path
):
    """Visualize RGB segmentation training history."""

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    settings = [
        (
            "loss",
            "Cross Entropy Loss"
        ),
        (
            "foreground_miou",
            "Foreground mIoU"
        ),
        (
            "foreground_dice",
            "Foreground Dice"
        )
    ]

    for ax, (metric, title) in zip(
        axes,
        settings
    ):

        ax.plot(
            history_df["epoch"],
            history_df[f"train_{metric}"],
            marker="o",
            markersize=4,
            color="#2563EB",
            label="Training"
        )

        ax.plot(
            history_df["epoch"],
            history_df[f"val_{metric}"],
            marker="s",
            markersize=4,
            color="#087E8B",
            label="Validation"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Lightweight RGB U-Net Training History",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

# RGB semantic segmentation color palette
SEGMENTATION_COLORS = np.array([
    [32, 32, 32],      # Background
    [56, 189, 248],    # Film
    [249, 115, 22],    # Basket
    [161, 98, 7],      # Cardboard
    [168, 85, 247],    # Video tape
    [239, 68, 68],     # Filament
    [34, 197, 94]      # Bag
], dtype=np.uint8)


def colorize_mask(mask):
    """Convert a class-index mask into an RGB image."""

    mask = np.asarray(mask, dtype=np.int64)

    if mask.min() < 0 or mask.max() >= len(
        SEGMENTATION_COLORS
    ):
        raise ValueError("Invalid segmentation labels.")

    return SEGMENTATION_COLORS[mask]


def create_segmentation_overlay(
    image,
    mask,
    alpha=0.45
):
    """Overlay predicted foreground regions on an RGB image."""

    image = np.asarray(
        image,
        dtype=np.float32
    )

    if image.max() > 1:
        image = image / 255.0

    colored_mask = (
        colorize_mask(mask).astype(np.float32)
        / 255.0
    )

    overlay = image.copy()

    foreground = mask != 0

    overlay[foreground] = (
        (1 - alpha) * image[foreground]
        + alpha * colored_mask[foreground]
    )

    return np.clip(overlay, 0, 1)


def plot_segmentation_examples(
    examples,
    class_names,
    output_path
):
    """Display RGB images, masks, predictions and overlays."""

    from matplotlib.patches import Patch

    num_examples = len(examples)

    fig, axes = plt.subplots(
        num_examples,
        4,
        figsize=(14, 3.5 * num_examples),
        squeeze=False
    )

    titles = [
        "RGB Input",
        "Ground Truth",
        "Predicted Mask",
        "Prediction Overlay"
    ]

    for row, example in enumerate(examples):

        image = example["image"]
        target = example["target"]
        prediction = example["prediction"]

        overlay = create_segmentation_overlay(
            image,
            prediction
        )

        panels = [
            image,
            colorize_mask(target),
            colorize_mask(prediction),
            overlay
        ]

        for col, panel in enumerate(panels):

            axes[row, col].imshow(panel)
            axes[row, col].axis("off")

            if row == 0:

                axes[row, col].set_title(
                    titles[col],
                    fontsize=12
                )

    handles = [
        Patch(
            facecolor=SEGMENTATION_COLORS[i] / 255.0,
            label=name
        )
        for i, name in enumerate(class_names)
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False
    )

    fig.suptitle(
        "SpectralRecycle AI - RGB Segmentation Results",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0.07, 1, 0.96]
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_per_class_segmentation(
    metrics_df,
    output_path
):
    """Plot IoU and Dice scores for individual classes."""

    x = np.arange(len(metrics_df))

    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(
        x - width / 2,
        metrics_df["iou"],
        width,
        label="IoU",
        color="#087E8B"
    )

    bars2 = ax.bar(
        x + width / 2,
        metrics_df["dice"],
        width,
        label="Dice",
        color="#2563EB"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.2f",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        metrics_df["class_name"],
        rotation=20
    )

    ax.set_ylim(0, 1.1)

    ax.set_ylabel("Score")

    ax.set_title(
        "RGB Segmentation - Per-Class Performance"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)
