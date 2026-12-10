
"""Final held-out evaluation of the RGB segmentation model."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.rgb_dataset import RGBSegmentationDataset

from src.rgb_unet import (
    LightweightUNet,
    count_parameters
)

from src.segmentation_training import get_device

from src.evaluation import SegmentationMetrics

from src.visualization import (
    plot_confusion_matrix,
    plot_segmentation_examples,
    plot_per_class_segmentation
)


@torch.inference_mode()
def benchmark_inference(
    model,
    image,
    device,
    warmup=10,
    repeats=50
):
    """Measure single-image forward-pass latency."""

    model.eval()

    image = image.unsqueeze(0).to(device)

    def synchronize():

        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(warmup):

        model(image)

    synchronize()

    durations = []

    for _ in range(repeats):

        synchronize()

        start = time.perf_counter()

        model(image)

        synchronize()

        durations.append(
            time.perf_counter() - start
        )

    durations = np.asarray(durations)

    median_seconds = float(
        np.median(durations)
    )

    return {
        "median_latency_ms": median_seconds * 1000,

        "mean_latency_ms": float(
            durations.mean() * 1000
        ),

        "std_latency_ms": float(
            durations.std() * 1000
        ),

        "fps": 1.0 / median_seconds
    }


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser(
        description="Evaluate RGB U-Net on the test set."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
    )

    parser.add_argument(
        "--num-examples",
        type=int,
        default=4
    )

    args = parser.parse_args()

    if args.num_examples <= 0:
        parser.error("--num-examples must be positive.")

    config = load_config(args.config)

    create_output_directories(config)

    settings = config["segmentation"]

    device = get_device(settings["device"])

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    models_dir = resolve_path(
        config["paths"]["models"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    checkpoint_path = (
        models_dir / "best_rgb_unet.pt"
    )

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            "Run python -m scripts.train_rgb first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["image_size"] != settings["image_size"]:

        raise ValueError(
            "Checkpoint and configuration image sizes differ."
        )

    model = LightweightUNet(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    num_classes = checkpoint[
        "model_config"
    ]["num_classes"]

    test_dataset = RGBSegmentationDataset(
        config,
        split="test",
        augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=(device.type == "cuda")
    )

    class_names = [
        test_dataset.dataset.id_to_name[i]
        for i in range(num_classes)
    ]

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - RGB TEST EVALUATION")
    print("=" * 60)

    print("Device:", device)
    print("Test images:", len(test_dataset))

    print(
        "Test sequences:",
        test_dataset.metadata["sequence_id"].nunique()
    )

    print("Best checkpoint epoch:", checkpoint["epoch"])

    print(
        "Trainable parameters:",
        f"{count_parameters(model):,}"
    )

    metrics = SegmentationMetrics(
        num_classes=num_classes,
        background_id=0
    )

    for images, masks in tqdm(
        test_loader,
        desc="Evaluating test images"
    ):

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        metrics.update(
            predictions,
            masks
        )

    scores = metrics.compute()

    print("\nOverall test performance:")

    for name in [
        "pixel_accuracy",
        "miou",
        "foreground_miou",
        "mean_dice",
        "foreground_dice"
    ]:

        print(
            f"{name.replace('_', ' ').title():22s}: "
            f"{scores[name]:.4f}"
        )

    per_class_df = pd.DataFrame({
        "class_id": range(num_classes),
        "class_name": class_names,
        "iou": scores["per_class_iou"],
        "dice": scores["per_class_dice"]
    })

    print("\nPer-class segmentation performance:")

    print(
        per_class_df.round(4)
        .to_string(index=False)
    )

    per_class_df.to_csv(
        results_dir / "rgb_test_per_class.csv",
        index=False
    )

    # Save pixel-level confusion matrix.
    cm = metrics.confusion_matrix

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        results_dir / "rgb_test_confusion.csv"
    )

    # Normalize each row by the number of true pixels.
    row_sums = cm.sum(
        axis=1,
        keepdims=True
    )

    normalized_cm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(
            cm,
            dtype=np.float64
        ),
        where=row_sums > 0
    )

    plot_confusion_matrix(
        normalized_cm,
        class_names,
        assets_dir / "rgb_test_confusion.png",
        title="RGB Segmentation - Normalized Confusion Matrix"
    )

    plot_per_class_segmentation(
        per_class_df,
        assets_dir / "rgb_test_per_class.png"
    )

    # Benchmark a single RGB image.
    sample_image, _ = test_dataset[0]

    timing = benchmark_inference(
        model,
        sample_image,
        device
    )

    model_size_mib = (
        checkpoint_path.stat().st_size
        / (1024 ** 2)
    )

    print("\nComputational performance:")

    print(
        "Median inference latency (ms):",
        round(timing["median_latency_ms"], 4)
    )

    print(
        "Estimated inference FPS:",
        round(timing["fps"], 2)
    )

    print(
        "Checkpoint size (MiB):",
        round(model_size_mib, 4)
    )

    # Select reproducible random examples.
    rng = np.random.default_rng(
        config["project"]["seed"]
    )

    example_indices = rng.choice(
        len(test_dataset),
        size=min(
            args.num_examples,
            len(test_dataset)
        ),
        replace=False
    )

    examples = []

    for index in example_indices:

        image, mask = test_dataset[int(index)]

        outputs = model(
            image.unsqueeze(0).to(device)
        )

        prediction = (
            outputs.argmax(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        examples.append({
            "image": image.permute(
                1, 2, 0
            ).numpy(),

            "target": mask.numpy(),

            "prediction": prediction
        })

    plot_segmentation_examples(
        examples,
        class_names,
        assets_dir / "rgb_segmentation_examples.png"
    )

    summary = {
        "architecture": "Lightweight U-Net",

        "device": str(device),

        "test_images": len(test_dataset),

        "test_sequences": int(
            test_dataset.metadata["sequence_id"].nunique()
        ),

        "best_epoch": checkpoint["epoch"],

        "trainable_parameters": count_parameters(model),

        "checkpoint_size_mib": model_size_mib,

        **scores,
        **timing,

        "example_indices": example_indices.tolist(),

        "test_evaluated": True
    }

    # Replace undefined metrics with JSON null.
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

    with (
        results_dir / "rgb_test_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            make_json_safe(summary),
            file,
            indent=4,
            allow_nan=False
        )

    print("\nSaved test reports and visualizations.")

    print("\nRGB test evaluation completed successfully!")


if __name__ == "__main__":
    main()
