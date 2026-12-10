
"""Train the lightweight RGB U-Net segmentation model."""

import argparse
import json
import time

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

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

from src.segmentation_training import (
    set_seed,
    get_device,
    compute_class_weights,
    train_one_epoch,
    validate_one_epoch
)

from src.visualization import (
    plot_segmentation_history
)


def main():

    parser = argparse.ArgumentParser(
        description="Train lightweight RGB U-Net."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    create_output_directories(config)

    settings = config["segmentation"]

    seed = config["project"]["seed"]

    set_seed(seed)

    device = get_device(settings["device"])

    epochs = (
        args.epochs
        if args.epochs is not None
        else settings["epochs"]
    )

    if epochs <= 0:
        parser.error("--epochs must be positive.")

    if args.smoke_test:
        epochs = 1

    suffix = "_smoke" if args.smoke_test else ""

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    models_dir = resolve_path(
        config["paths"]["models"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    train_dataset = RGBSegmentationDataset(
        config,
        split="train",
        augment=True
    )

    val_dataset = RGBSegmentationDataset(
        config,
        split="validation",
        augment=False
    )

    weight_dataset = RGBSegmentationDataset(
        config,
        split="train",
        augment=False
    )

    num_classes = settings["num_classes"]

    train_loader = DataLoader(
        train_dataset,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["num_workers"],
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=(device.type == "cuda")
    )

    model = LightweightUNet(
        in_channels=settings["in_channels"],
        num_classes=num_classes,
        base_channels=settings["base_channels"]
    ).to(device)

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - RGB U-NET TRAINING")
    print("=" * 60)

    print("Device:", device)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Batch size:", settings["batch_size"])
    print("Epochs:", epochs)

    print(
        "Trainable parameters:",
        f"{count_parameters(model):,}"
    )

    class_weights = None

    if settings["use_class_weights"]:

        weights, counts, frequencies = (
            compute_class_weights(
                weight_dataset,
                num_classes
            )
        )

        class_weights = weights.to(device)

        class_names = [
            train_dataset.dataset.id_to_name[i]
            for i in range(num_classes)
        ]

        weight_table = pd.DataFrame({
            "class_id": range(num_classes),
            "class_name": class_names,
            "pixel_count": counts.numpy().astype("int64"),
            "frequency": frequencies.numpy(),
            "weight": weights.numpy()
        })

        print("\nTraining pixel distribution:")

        print(
            weight_table.round(6)
            .to_string(index=False)
        )

        weight_table.to_csv(
            results_dir
            / f"rgb_class_weights{suffix}.csv",
            index=False
        )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_score = -float("inf")
    best_epoch = 0

    history = []

    checkpoint_path = (
        models_dir / f"best_rgb_unet{suffix}.pt"
    )

    start_training = time.perf_counter()

    for epoch in range(1, epochs + 1):

        start_epoch = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            num_classes
        )

        val_metrics = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            num_classes
        )

        score = val_metrics["foreground_miou"]

        scheduler.step(score)

        elapsed = time.perf_counter() - start_epoch

        record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "epoch_seconds": elapsed
        }

        for name, value in train_metrics.items():

            if isinstance(value, (int, float)):
                record[f"train_{name}"] = value

        for name, value in val_metrics.items():

            if isinstance(value, (int, float)):
                record[f"val_{name}"] = value

        history.append(record)

        print(
            f"\nEpoch {epoch:02d}/{epochs:02d} | "
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f}"
        )

        print(
            f"Train fg-mIoU: "
            f"{train_metrics['foreground_miou']:.4f} | "
            f"Val fg-mIoU: {score:.4f} | "
            f"Val fg-Dice: "
            f"{val_metrics['foreground_dice']:.4f}"
        )

        print(
            f"Val pixel accuracy: "
            f"{val_metrics['pixel_accuracy']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if score > best_score:

            best_score = score
            best_epoch = epoch

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),

                "model_config": {
                    "in_channels": settings["in_channels"],
                    "num_classes": num_classes,
                    "base_channels": settings["base_channels"]
                },

                "image_size": settings["image_size"],

                "class_weights": (
                    class_weights.detach().cpu()
                    if class_weights is not None
                    else None
                ),

                "validation_metrics": val_metrics,

                "trainable_parameters": count_parameters(
                    model
                )
            }

            torch.save(
                checkpoint,
                checkpoint_path
            )

            print("Best checkpoint saved.")

        history_df = pd.DataFrame(history)

        history_df.to_csv(
            results_dir
            / f"rgb_training_history{suffix}.csv",
            index=False
        )

    total_seconds = (
        time.perf_counter() - start_training
    )

    plot_segmentation_history(
        history_df,
        assets_dir
        / f"rgb_training_history{suffix}.png"
    )

    metadata = {
        "architecture": "Lightweight U-Net",
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_validation_foreground_miou": best_score,
        "trainable_parameters": count_parameters(model),
        "training_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "training_seconds": total_seconds,
        "smoke_test": args.smoke_test,
        "test_evaluated": False
    }

    with (
        results_dir
        / f"rgb_training_metadata{suffix}.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 60)
    print("RGB TRAINING SUMMARY")
    print("=" * 60)

    print("Best epoch:", best_epoch)

    print(
        "Best validation foreground mIoU:",
        round(best_score, 4)
    )

    print(
        "Total training time (minutes):",
        round(total_seconds / 60, 2)
    )

    print("Best checkpoint:", checkpoint_path)

    print("\nRGB training completed successfully!")

    print("Test set remains reserved.")


if __name__ == "__main__":
    main()
