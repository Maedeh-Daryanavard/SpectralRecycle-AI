
"""Integration tests using locally trained models."""

import numpy as np
import pytest

from src.config import load_config, resolve_path
from src.inference import SpectralRecyclePredictor


pytestmark = pytest.mark.integration


@pytest.fixture
def config():

    settings = load_config()

    settings["segmentation"]["device"] = "cpu"

    return settings


def require_model(config, filename):

    path = (
        resolve_path(config["paths"]["models"])
        / filename
    )

    if not path.is_file():

        pytest.skip(
            f"Model artifact unavailable: {filename}"
        )


def test_rgb_inference(config):

    require_model(
        config,
        "best_rgb_unet.pt"
    )

    predictor = SpectralRecyclePredictor(
        config,
        mode="rgb"
    )

    image = np.zeros(
        (256, 256, 3),
        dtype=np.uint8
    )

    result = predictor.predict_rgb(image)

    assert result["mask"].shape == (256, 256)

    assert result["mask"].min() >= 0

    assert result["mask"].max() <= 6

    assert result["latency_ms"] > 0


def test_spectral_inference(config):

    num_bands = config["fusion"]["selected_bands"]

    require_model(
        config,
        f"spectral_svm_{num_bands}_bands.joblib"
    )

    predictor = SpectralRecyclePredictor(
        config,
        mode="spectral"
    )

    spectrum = np.linspace(
        100,
        1000,
        224
    )

    result = predictor.predict_spectrum(
        spectrum
    )

    assert result["class_id"] in range(1, 7)

    assert result["num_bands"] == num_bands


def test_invalid_spectrum_length(config):

    num_bands = config["fusion"]["selected_bands"]

    require_model(
        config,
        f"spectral_svm_{num_bands}_bands.joblib"
    )

    predictor = SpectralRecyclePredictor(
        config,
        mode="spectral"
    )

    with pytest.raises(ValueError):

        predictor.predict_spectrum(
            np.ones(15)
        )


def test_multimodal_inference(config):

    num_bands = config["fusion"]["selected_bands"]

    require_model(
        config,
        "best_rgb_unet.pt"
    )

    require_model(
        config,
        f"spectral_svm_{num_bands}_bands.joblib"
    )

    metadata_path = (
        resolve_path(config["paths"]["results"])
        / "fusion_selection_metadata.json"
    )

    if not metadata_path.is_file():

        pytest.skip(
            "Fusion selection metadata unavailable."
        )

    predictor = SpectralRecyclePredictor(
        config,
        mode="fusion"
    )

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(256, 256, 3),
        dtype=np.uint8
    )

    cube = rng.integers(
        100, 1000,
        size=(224, 256, 256),
        dtype=np.uint16
    )

    result = predictor.predict_fusion(
        image,
        cube
    )

    assert result["mask"].shape == (256, 256)

    assert result["rgb_mask"].shape == (256, 256)

    np.testing.assert_array_equal(
        result["mask"] != 0,
        result["rgb_mask"] != 0
    )

    assert result["changed_pixels"] >= 0
