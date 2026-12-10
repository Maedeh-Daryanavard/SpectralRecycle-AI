
"""Prepare a local RGB-HSI inference demonstration."""

import shutil

import numpy as np
import tifffile

from PIL import Image

from src.config import load_config, resolve_path
from src.rgb_dataset import RGBSegmentationDataset


def main():

    config = load_config()

    dataset = RGBSegmentationDataset(
        config,
        split="validation",
        augment=False
    )

    rng = np.random.default_rng(
        config["project"]["seed"]
    )

    index = int(
        rng.integers(len(dataset))
    )

    sample_id = dataset.get_sample_id(
        index
    )

    source = dataset.dataset

    rgb = source.load_rgb(
        sample_id
    )

    cube = source.load_cube(
        sample_id
    )

    output_dir = resolve_path(
        "data/demo"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    Image.fromarray(rgb).save(
        output_dir / "rgb.png"
    )

    tifffile.imwrite(
        output_dir / "hsi.tif",
        cube
    )

    print("\nDemo sample:", sample_id)
    print("Split: validation")
    print("RGB shape:", rgb.shape)
    print("HSI shape:", cube.shape)

    print("\nSaved:")
    print(output_dir / "rgb.png")
    print(output_dir / "hsi.tif")

    print("\nDemo preparation completed!")


if __name__ == "__main__":
    main()
