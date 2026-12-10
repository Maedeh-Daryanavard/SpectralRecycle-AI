
"""Unit tests for region-level spectral fusion."""

import numpy as np
import pytest

from src.multimodal_fusion import RegionSpectralFusion


class MockSpectralClassifier:

    def __init__(self, predicted_class=3, margin=1.2):

        self.classes_ = np.arange(1, 7)

        self.predicted_class = predicted_class

        self.margin = margin

    def predict(self, X):

        return np.full(
            len(X),
            self.predicted_class
        )

    def decision_function(self, X):

        scores = np.zeros(
            (len(X), 6)
        )

        scores[
            :,
            self.predicted_class - 1
        ] = self.margin

        return scores


@pytest.fixture
def fusion_config():

    return {
        "fusion": {
            "min_region_pixels": 50,
            "min_core_pixels": 50,
            "connectivity": 8,
            "selected_bands": 20,
            "protected_classes": []
        }
    }


def create_fusion(config, margin=1.2):

    artifact = {
        "model": MockSpectralClassifier(
            predicted_class=3,
            margin=margin
        ),
        "band_indices": list(range(20)),
        "original_num_bands": 224,
        "class_ids": list(range(1, 7))
    }

    return RegionSpectralFusion(
        artifact,
        config
    )


@pytest.fixture
def synthetic_inputs():

    mask = np.zeros(
        (32, 32),
        dtype=np.int64
    )

    mask[5:27, 5:27] = 1

    cube = np.ones(
        (32, 32, 224),
        dtype=np.float32
    )

    return mask, cube


def test_band_selection(
    fusion_config,
    synthetic_inputs
):

    fusion = create_fusion(fusion_config)

    _, cube = synthetic_inputs

    reduced = fusion.prepare_cube(cube)

    assert reduced.shape == (32, 32, 20)


def test_high_margin_override(
    fusion_config,
    synthetic_inputs
):

    fusion = create_fusion(
        fusion_config,
        margin=1.2
    )

    mask, cube = synthetic_inputs

    refined, records = fusion.refine(
        mask,
        cube,
        erosion_iterations=2,
        min_margin=1.0
    )

    assert np.all(
        refined[mask == 1] == 3
    )

    assert records[0]["changed"]

    assert records[0]["status"] == "spectral_override"


def test_low_margin_preserves_rgb(
    fusion_config,
    synthetic_inputs
):

    fusion = create_fusion(
        fusion_config,
        margin=0.3
    )

    mask, cube = synthetic_inputs

    refined, records = fusion.refine(
        mask,
        cube,
        erosion_iterations=2,
        min_margin=1.0
    )

    np.testing.assert_array_equal(
        refined,
        mask
    )

    assert not records[0]["changed"]

    assert records[0]["status"] == "rgb_preserved"


def test_foreground_geometry_preserved(
    fusion_config,
    synthetic_inputs
):

    fusion = create_fusion(fusion_config)

    mask, cube = synthetic_inputs

    refined, _ = fusion.refine(
        mask,
        cube,
        erosion_iterations=2,
        min_margin=1.0
    )

    np.testing.assert_array_equal(
        refined != 0,
        mask != 0
    )


def test_small_region_preserved(
    fusion_config
):

    fusion = create_fusion(fusion_config)

    mask = np.zeros(
        (32, 32),
        dtype=np.int64
    )

    mask[5:8, 5:8] = 1

    cube = np.ones(
        (32, 32, 224),
        dtype=np.float32
    )

    refined, records = fusion.refine(
        mask,
        cube
    )

    np.testing.assert_array_equal(
        refined,
        mask
    )

    assert len(records) == 0


def test_empty_foreground(
    fusion_config
):

    fusion = create_fusion(fusion_config)

    mask = np.zeros(
        (32, 32),
        dtype=np.int64
    )

    cube = np.ones(
        (32, 32, 224),
        dtype=np.float32
    )

    refined, records = fusion.refine(
        mask,
        cube
    )

    assert np.count_nonzero(refined) == 0

    assert records == []


def test_spatial_shape_mismatch(
    fusion_config,
    synthetic_inputs
):

    fusion = create_fusion(fusion_config)

    mask, _ = synthetic_inputs

    cube = np.zeros(
        (64, 64, 224)
    )

    with pytest.raises(ValueError):

        fusion.refine(mask, cube)


def test_protected_class(
    fusion_config,
    synthetic_inputs
):

    fusion_config["fusion"]["protected_classes"] = [1]

    fusion = create_fusion(fusion_config)

    mask, cube = synthetic_inputs

    refined, records = fusion.refine(
        mask,
        cube
    )

    np.testing.assert_array_equal(
        refined,
        mask
    )

    assert records == []


def test_insufficient_core_pixels(
    fusion_config
):

    fusion = create_fusion(fusion_config)

    mask = np.zeros(
        (32, 32),
        dtype=np.int64
    )

    mask[5:13, 5:13] = 1

    cube = np.ones(
        (32, 32, 224),
        dtype=np.float32
    )

    refined, records = fusion.refine(
        mask,
        cube,
        erosion_iterations=3
    )

    np.testing.assert_array_equal(
        refined,
        mask
    )

    assert records[0]["status"] == (
        "insufficient_core_pixels"
    )
