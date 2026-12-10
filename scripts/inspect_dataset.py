
"""Inspect dataset metadata and verify sample loading."""

from pprint import pprint

import numpy as np

from src.dataset import SpectralWasteDataset


def main():

    dataset = SpectralWasteDataset()

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - DATASET INSPECTION")
    print("=" * 60)

    print("\nDataset root:")
    print(dataset.root)

    print("\nDataset statistics:")
    pprint(dataset.summary())

    sample_id = next(
        (
            sid for sid in dataset.get_sample_ids()
            if {"rgb", "hsi", "cube"}.issubset(
                dataset.sample_index[sid]
            )
        ),
        None
    )

    if sample_id is None:
        raise RuntimeError(
            "No sample contains all required modalities."
        )

    print("\nSample metadata:")
    pprint(dataset.get_metadata(sample_id))

    print("\nLoading RGB data...")

    rgb_image, rgb_mask = dataset.load_rgb_sample(
        sample_id
    )

    print("RGB image shape:", rgb_image.shape)
    print("RGB image dtype:", rgb_image.dtype)
    print("RGB mask shape:", rgb_mask.shape)
    print("RGB mask classes:", np.unique(rgb_mask))

    print("\nLoading hyperspectral data...")

    cube, hsi_mask = dataset.load_spectral_sample(
        sample_id
    )

    print("HSI cube shape:", cube.shape)
    print("HSI cube dtype:", cube.dtype)
    print("HSI mask shape:", hsi_mask.shape)
    print("HSI mask classes:", np.unique(hsi_mask))

    print("\nRGB metadata table:")

    rgb_df = dataset.get_rgb_dataframe()

    print(rgb_df.head())
    print("Table shape:", rgb_df.shape)

    print("\nDataset inspection completed successfully!")


if __name__ == "__main__":
    main()
