
"""Mask-guided hyperspectral feature extraction."""

from typing import Optional

import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from src.dataset import SpectralWasteDataset
from src.preprocessing import (
    cube_to_hwc,
    validate_cube_mask,
    erode_class_mask
)


class SpectralFeatureExtractor:
    """Extract class-level spectral signatures."""

    def __init__(
        self,
        dataset: SpectralWasteDataset
    ):

        self.dataset = dataset
        self.config = dataset.config

        spectral_config = self.config["spectral"]

        self.num_bands = dataset.num_bands
        self.background_id = dataset.background_id

        self.min_pixels = spectral_config[
            "min_class_pixels"
        ]

        self.erosion_iterations = spectral_config[
            "mask_erosion"
        ]

        self.id_to_name = dataset.id_to_name

    def extract_class_spectra(
        self,
        cube: np.ndarray,
        mask: np.ndarray
    ) -> list:
        """Extract mean and std spectra per foreground class."""

        cube_hwc = cube_to_hwc(
            cube,
            num_bands=self.num_bands
        )

        validate_cube_mask(cube_hwc, mask)

        results = []

        for class_id in np.unique(mask):

            class_id = int(class_id)

            if class_id == self.background_id:
                continue

            if class_id not in self.id_to_name:
                continue

            class_mask = erode_class_mask(
                mask,
                class_id,
                iterations=self.erosion_iterations
            )

            if class_mask.sum() < self.min_pixels:
                continue

            pixels = cube_hwc[class_mask].astype(
                np.float32
            )

            valid = np.isfinite(pixels).all(axis=1)
            pixels = pixels[valid]

            if len(pixels) < self.min_pixels:
                continue

            results.append({
                "class_id": class_id,
                "class_name": self.id_to_name[class_id],
                "num_pixels": len(pixels),
                "mean_spectrum": pixels.mean(axis=0),
                "std_spectrum": pixels.std(axis=0)
            })

        return results

    def extract_sample(
        self,
        sample_id: str
    ) -> list:
        """Extract spectral signatures from one sample."""

        cube, mask = self.dataset.load_spectral_sample(
            sample_id
        )

        return self.extract_class_spectra(cube, mask)

    def build_feature_table(
        self,
        max_images: Optional[int] = None
    ) -> tuple:
        """Build a class-level spectral feature dataset."""

        sample_ids = self.dataset.get_sample_ids()

        if max_images is not None:
            sample_ids = sample_ids[:max_images]

        records = []
        errors = []

        for sample_id in tqdm(
            sample_ids,
            desc="Extracting spectral features"
        ):

            try:

                metadata = self.dataset.get_metadata(
                    sample_id
                )

                spectra = self.extract_sample(sample_id)

                for spectrum in spectra:

                    row = {
                        "sample_id": sample_id,
                        "sequence_id": metadata["sequence_id"],
                        "split": metadata["split"],
                        "class_id": spectrum["class_id"],
                        "class_name": spectrum["class_name"],
                        "num_pixels": spectrum["num_pixels"]
                    }

                    for band, value in enumerate(
                        spectrum["mean_spectrum"]
                    ):

                        row[f"band_{band}"] = float(value)

                    records.append(row)

            except Exception as error:

                errors.append({
                    "sample_id": sample_id,
                    "error": str(error)
                })

        metadata_columns = [
            "sample_id",
            "sequence_id",
            "split",
            "class_id",
            "class_name",
            "num_pixels"
        ]

        band_columns = [
            f"band_{i}"
            for i in range(self.num_bands)
        ]

        features_df = pd.DataFrame(
            records,
            columns=metadata_columns + band_columns
        )

        errors_df = pd.DataFrame(
            errors,
            columns=["sample_id", "error"]
        )

        return features_df, errors_df
