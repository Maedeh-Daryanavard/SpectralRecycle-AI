
"""Unit tests for spectral preprocessing."""

import numpy as np
import pytest

from src.preprocessing import (
    cube_to_hwc,
    snv_transform,
    erode_class_mask
)


def test_cube_to_hwc_channels_first():

    cube = np.zeros(
        (224, 16, 16),
        dtype=np.float32
    )

    result = cube_to_hwc(
        cube,
        num_bands=224
    )

    assert result.shape == (16, 16, 224)


def test_cube_to_hwc_channels_last():

    cube = np.zeros(
        (16, 16, 224),
        dtype=np.float32
    )

    result = cube_to_hwc(
        cube,
        num_bands=224
    )

    assert result.shape == cube.shape

    np.testing.assert_array_equal(
        result,
        cube
    )


def test_cube_preserves_values():

    cube = np.arange(
        224 * 8 * 8
    ).reshape(224, 8, 8)

    result = cube_to_hwc(
        cube,
        num_bands=224
    )

    np.testing.assert_array_equal(
        result[3, 4, :],
        cube[:, 3, 4]
    )


def test_invalid_cube_dimensions():

    cube = np.zeros((16, 16))

    with pytest.raises(ValueError):

        cube_to_hwc(
            cube,
            num_bands=224
        )


def test_snv_zero_mean_unit_variance():

    X = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0]
    ])

    result = snv_transform(X)

    np.testing.assert_allclose(
        result.mean(axis=1),
        0.0,
        atol=1e-6
    )

    np.testing.assert_allclose(
        result.std(axis=1),
        1.0,
        atol=1e-6
    )


def test_snv_constant_spectrum():

    X = np.ones((2, 20))

    result = snv_transform(X)

    assert np.isfinite(result).all()

    np.testing.assert_allclose(
        result,
        0.0
    )



def test_mask_erosion_reduces_area():

    mask = np.zeros(
        (32, 32),
        dtype=np.uint8
    )

    mask[8:24, 8:24] = 1

    result = erode_class_mask(
        mask,
        class_id=1,
        iterations=2
    )

    original_region = mask == 1

    assert result.shape == mask.shape

    assert 0 < result.sum() < original_region.sum()

    assert np.all(
        ~result.astype(bool) | original_region
    )
