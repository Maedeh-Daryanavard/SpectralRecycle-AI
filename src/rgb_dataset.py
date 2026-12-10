
"""PyTorch dataset for RGB semantic segmentation."""

import json

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset

from src.config import resolve_path
from src.dataset import SpectralWasteDataset


def load_sequence_assignments(config):
    """Load the sequence-disjoint split assignments."""

    metadata_path = (
        resolve_path(config["paths"]["results"])
        / "split_metadata.json"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Run python -m scripts.prepare_splits first."
        )

    with metadata_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    assignments = metadata["sequence_assignments"]

    sequence_to_split = {}

    for split_name, sequences in assignments.items():

        for sequence_id in sequences:

            if sequence_id in sequence_to_split:
                raise ValueError(
                    f"Duplicate sequence: {sequence_id}"
                )

            sequence_to_split[sequence_id] = split_name

    return sequence_to_split


class RGBSegmentationDataset(Dataset):
    """RGB images and semantic segmentation masks."""

    def __init__(
        self,
        config,
        split="train",
        augment=False
    ):

        self.config = config
        self.split = split
        self.augment = augment

        self.dataset = SpectralWasteDataset(config)

        settings = config["segmentation"]

        self.image_size = settings["image_size"]
        self.num_classes = settings["num_classes"]

        sequence_to_split = load_sequence_assignments(
            config
        )

        self.metadata = self.dataset.get_rgb_dataframe()

        self.metadata["group_split"] = (
            self.metadata["sequence_id"]
            .map(sequence_to_split)
        )

        self.unassigned_count = int(
            self.metadata["group_split"].isna().sum()
        )

        self.metadata = (
            self.metadata[
                self.metadata["group_split"] == split
            ]
            .reset_index(drop=True)
        )

        if self.metadata.empty:

            raise ValueError(
                f"No RGB samples found for split: {split}"
            )

    def __len__(self):

        return len(self.metadata)

    def __getitem__(self, index):

        row = self.metadata.iloc[index]

        sample_id = row["sample_id"]

        image, mask = self.dataset.load_rgb_sample(
            sample_id
        )

        if image.shape[:2] != mask.shape:

            raise ValueError(
                f"Image-mask mismatch: {sample_id}"
            )

        image = Image.fromarray(image)

        mask = Image.fromarray(
            mask.astype(np.uint8)
        )

        target_size = (
            self.image_size,
            self.image_size
        )

        image = image.resize(
            target_size,
            resample=Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            target_size,
            resample=Image.Resampling.NEAREST
        )

        image = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        mask = np.array(
            mask,
            dtype=np.int64
        )

        if self.augment:

            if torch.rand(1).item() < 0.5:

                image = np.flip(image, axis=1)
                mask = np.flip(mask, axis=1)

            if torch.rand(1).item() < 0.5:

                image = np.flip(image, axis=0)
                mask = np.flip(mask, axis=0)

        if (
            mask.min() < 0
            or mask.max() >= self.num_classes
        ):

            raise ValueError(
                f"Invalid mask labels: {sample_id}"
            )

        image = np.ascontiguousarray(
            image.transpose(2, 0, 1)
        )

        mask = np.ascontiguousarray(mask)

        image_tensor = torch.from_numpy(image).float()

        mask_tensor = torch.from_numpy(mask).long()

        return image_tensor, mask_tensor

    def get_sample_id(self, index):

        return self.metadata.iloc[index]["sample_id"]
