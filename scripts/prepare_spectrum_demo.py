
"""Prepare a spectral signature for inference testing."""

import numpy as np
import tifffile

from src.config import load_config, resolve_path
from src.preprocessing import cube_to_hwc


def main():

    config = load_config()

    demo_dir = resolve_path("data/demo")

    cube = tifffile.imread(
        demo_dir / "hsi.tif"
    )

    cube = cube_to_hwc(
        cube,
        num_bands=config["dataset"]["num_spectral_bands"]
    )

    height, width, _ = cube.shape

    center_y = height // 2
    center_x = width // 2

    region = cube[
        center_y - 10:center_y + 10,
        center_x - 10:center_x + 10,
        :
    ]

    spectrum = region.astype(
        np.float64
    ).mean(axis=(0, 1))

    np.save(
        demo_dir / "spectrum.npy",
        spectrum
    )

    print("Cube shape:", cube.shape)
    print("Region shape:", region.shape)
    print("Spectrum shape:", spectrum.shape)
    print("Saved:", demo_dir / "spectrum.npy")


if __name__ == "__main__":
    main()
