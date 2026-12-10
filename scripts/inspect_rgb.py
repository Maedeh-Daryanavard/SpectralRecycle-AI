
"""Inspect RGB datasets and verify U-Net architecture."""

import torch

from torch.utils.data import DataLoader

from src.config import load_config

from src.rgb_dataset import RGBSegmentationDataset

from src.rgb_unet import (
    LightweightUNet,
    count_parameters
)


def main():

    config = load_config()

    settings = config["segmentation"]

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - RGB INSPECTION")
    print("=" * 60)

    datasets = {}

    for split in [
        "train",
        "validation",
        "test"
    ]:

        dataset = RGBSegmentationDataset(
            config,
            split=split,
            augment=False
        )

        datasets[split] = dataset

        print(
            f"{split:12s}: "
            f"{len(dataset)} images"
        )

    print(
        "\nUnassigned RGB images:",
        datasets["train"].unassigned_count
    )

    train_groups = set(
        datasets["train"].metadata["sequence_id"]
    )

    val_groups = set(
        datasets["validation"].metadata["sequence_id"]
    )

    test_groups = set(
        datasets["test"].metadata["sequence_id"]
    )

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    print("Sequence overlap: None")

    image, mask = datasets["train"][0]

    print("\nSingle sample inspection:")

    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)

    print(
        "Image range:",
        image.min().item(),
        image.max().item()
    )

    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)

    print(
        "Mask classes:",
        torch.unique(mask).tolist()
    )

    loader = DataLoader(
        datasets["train"],
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=0
    )

    images, masks = next(iter(loader))

    print("\nBatch inspection:")

    print("Image batch:", images.shape)
    print("Mask batch:", masks.shape)

    model = LightweightUNet(
        in_channels=settings["in_channels"],
        num_classes=settings["num_classes"],
        base_channels=settings["base_channels"]
    )

    model.eval()

    print(
        "\nTrainable parameters:",
        f"{count_parameters(model):,}"
    )

    with torch.inference_mode():

        outputs = model(images)

    print("Model output:", outputs.shape)

    predictions = outputs.argmax(dim=1)

    print(
        "Prediction shape:",
        predictions.shape
    )

    assert outputs.shape == (
        images.shape[0],
        settings["num_classes"],
        images.shape[2],
        images.shape[3]
    )

    assert predictions.shape == masks.shape

    criterion = torch.nn.CrossEntropyLoss()

    loss = criterion(outputs, masks)

    print(
        "Initial loss:",
        round(loss.item(), 4)
    )

    print("\nRGB inspection completed successfully!")


if __name__ == "__main__":
    main()
