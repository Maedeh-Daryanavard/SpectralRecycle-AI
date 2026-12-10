
"""Training utilities for RGB semantic segmentation."""

import random

import numpy as np
import torch

from tqdm.auto import tqdm

from src.evaluation import SegmentationMetrics


def set_seed(seed=42):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device="auto"):
    """Select the available computing device."""

    if device == "auto":

        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    return torch.device(device)


def compute_class_weights(
    dataset,
    num_classes
):
    """Calculate class weights using training masks only."""

    counts = torch.zeros(
        num_classes,
        dtype=torch.float64
    )

    for index in tqdm(
        range(len(dataset)),
        desc="Calculating class weights"
    ):

        _, mask = dataset[index]

        counts += torch.bincount(
            mask.reshape(-1),
            minlength=num_classes
        )

    if counts.sum() == 0:
        raise ValueError("No training pixels found.")

    frequencies = counts / counts.sum()

    weights = torch.zeros_like(frequencies)

    present = counts > 0

    weights[present] = (
        1.0 / torch.sqrt(
            frequencies[present] + 1e-8
        )
    )

    weights[present] /= weights[present].mean()

    return (
        weights.float(),
        counts,
        frequencies
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    num_classes
):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    total_images = 0

    metrics = SegmentationMetrics(
        num_classes=num_classes
    )

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, masks in progress:

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        optimizer.step()

        predictions = outputs.detach().argmax(dim=1)

        metrics.update(predictions, masks)

        batch_size = images.shape[0]

        total_loss += loss.item() * batch_size
        total_images += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    result = metrics.compute()

    result["loss"] = (
        total_loss / total_images
    )

    return result


@torch.inference_mode()
def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
    num_classes
):
    """Evaluate the model without updating weights."""

    model.eval()

    total_loss = 0.0
    total_images = 0

    metrics = SegmentationMetrics(
        num_classes=num_classes
    )

    for images, masks in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        loss = criterion(outputs, masks)

        predictions = outputs.argmax(dim=1)

        metrics.update(predictions, masks)

        batch_size = images.shape[0]

        total_loss += loss.item() * batch_size
        total_images += batch_size

    result = metrics.compute()

    result["loss"] = (
        total_loss / total_images
    )

    return result
