
"""Dataset loading utilities for the SpectralWaste dataset."""

import json
from pathlib import Path
from collections import Counter, defaultdict
from typing import Optional

import numpy as np
import pandas as pd
import tifffile

from PIL import Image

from src.config import load_config, resolve_path


class SpectralWasteDataset:
    """Manage RGB, hyperspectral and annotation data."""

    def __init__(self, config: Optional[dict] = None):

        self.config = (
            config if config is not None else load_config()
        )

        dataset_config = self.config["dataset"]

        self.root = resolve_path(dataset_config["root"])

        self.num_bands = dataset_config["num_spectral_bands"]
        self.background_id = dataset_config["background_id"]

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}"
            )

        self.categories = self._read_json(
            self.root / dataset_config["categories_file"]
        )["categories"]

        self.samples = self._read_json(
            self.root / dataset_config["samples_file"]
        )["samples"]

        self.id_to_name = {
            int(category["id"]): category["name"]
            for category in self.categories
        }

        self.name_to_id = {
            category["name"]: int(category["id"])
            for category in self.categories
        }

        self.rgb_samples = [
            sample for sample in self.samples
            if sample["group"]["name"] == "rgb"
        ]

        self.sample_index = self._build_sample_index()

    @staticmethod
    def _read_json(path: Path) -> dict:
        """Read a JSON metadata file."""

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _build_sample_index(self) -> dict:
        """Group modality records by physical sample ID."""

        index = defaultdict(dict)

        for sample in self.samples:

            sample_id = sample["sample_id"]
            modality = sample["group"]["name"]

            if modality in index[sample_id]:
                raise ValueError(
                    f"Duplicate modality: {sample_id}, {modality}"
                )

            index[sample_id][modality] = sample

        return dict(index)

    def __len__(self) -> int:
        """Return the number of RGB sample records."""

        return len(self.rgb_samples)

    def get_sample_ids(self) -> list:
        """Return physical sample IDs with RGB records."""

        return [
            sample["sample_id"]
            for sample in self.rgb_samples
        ]

    def get_record(
        self,
        sample_id: str,
        modality: str
    ) -> dict:
        """Return metadata for a specific modality."""

        if sample_id not in self.sample_index:
            raise KeyError(
                f"Unknown sample ID: {sample_id}"
            )

        group = self.sample_index[sample_id]

        if modality not in group:
            raise KeyError(
                f"Modality '{modality}' not found "
                f"for sample '{sample_id}'"
            )

        return group[modality]

    def get_image_path(
        self,
        sample_id: str,
        modality: str
    ) -> Path:
        """Return the image or spectral cube path."""

        record = self.get_record(sample_id, modality)

        return self.root / record["filepath"]

    def get_mask_path(
        self,
        sample_id: str,
        modality: str
    ) -> Path:
        """Return the ground-truth mask path."""

        record = self.get_record(sample_id, modality)

        return (
            self.root
            / record["ground_truth"]["mask_path"]
        )

    def load_rgb(self, sample_id: str) -> np.ndarray:
        """Load an RGB image."""

        path = self.get_image_path(sample_id, "rgb")

        with Image.open(path) as image:
            return np.array(image.convert("RGB"))

    def load_mask(
        self,
        sample_id: str,
        modality: str = "rgb"
    ) -> np.ndarray:
        """Load an annotation mask without changing class IDs."""

        path = self.get_mask_path(sample_id, modality)

        with Image.open(path) as mask:
            array = np.array(mask)

        if array.ndim != 2:
            raise ValueError(
                f"Expected a 2D class mask, got {array.shape}"
            )

        return array

    def load_cube(self, sample_id: str) -> np.ndarray:
        """Load a hyperspectral TIFF cube."""

        path = self.get_image_path(sample_id, "cube")

        cube = tifffile.imread(path)

        if cube.ndim != 3:
            raise ValueError(
                f"Expected a 3D cube, got {cube.shape}"
            )

        return cube

    def load_spectral_sample(
        self,
        sample_id: str
    ) -> tuple:
        """Load a spectral cube and its corresponding mask."""

        cube = self.load_cube(sample_id)
        mask = self.load_mask(sample_id, modality="hsi")

        return cube, mask

    def load_rgb_sample(
        self,
        sample_id: str
    ) -> tuple:
        """Load an RGB image and its corresponding mask."""

        image = self.load_rgb(sample_id)
        mask = self.load_mask(sample_id, modality="rgb")

        return image, mask

    def get_metadata(self, sample_id: str) -> dict:
        """Return sample-level metadata."""

        record = self.get_record(sample_id, "rgb")

        return {
            "sample_id": sample_id,
            "sequence_id": record.get("sequence_id"),
            "split": record.get("split"),
            "classes": record.get("classes", [])
        }

    def get_rgb_dataframe(self) -> pd.DataFrame:
        """Build a metadata table for RGB segmentation."""

        records = []

        for sample in self.rgb_samples:

            ground_truth = sample.get("ground_truth", {})

            records.append({
                "sample_id": sample["sample_id"],
                "sequence_id": sample.get("sequence_id"),
                "original_split": sample.get("split"),
                "image_path": sample.get("filepath"),
                "mask_path": ground_truth.get("mask_path")
            })

        return pd.DataFrame(records)

    def summary(self) -> dict:
        """Return dataset statistics."""

        return {
            "total_records": len(self.samples),
            "physical_samples": len(self.sample_index),
            "rgb_samples": len(self.rgb_samples),
            "num_categories": len(self.categories),
            "categories": self.id_to_name,
            "modalities": dict(
                Counter(
                    sample["group"]["name"]
                    for sample in self.samples
                )
            ),
            "original_splits": dict(
                Counter(
                    sample.get("split")
                    for sample in self.rgb_samples
                )
            )
        }
