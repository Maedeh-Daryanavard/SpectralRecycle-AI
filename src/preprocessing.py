
"""Preprocessing utilities for hyperspectral material classification."""

import numpy as np

from scipy.ndimage import binary_erosion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


def cube_to_hwc(
    cube: np.ndarray,
    num_bands: int = 224
) -> np.ndarray:
    """Convert a hyperspectral cube to HWC format."""

    if cube.ndim != 3:
        raise ValueError(
            f"Expected a 3D cube, got {cube.shape}"
        )

    if cube.shape[-1] == num_bands:
        return cube

    if cube.shape[0] == num_bands:
        return np.moveaxis(cube, 0, -1)

    raise ValueError(
        f"Cannot identify spectral axis: {cube.shape}"
    )


def validate_cube_mask(
    cube_hwc: np.ndarray,
    mask: np.ndarray
) -> None:
    """Validate spatial alignment between cube and mask."""

    if mask.ndim != 2:
        raise ValueError(
            f"Expected a 2D mask, got {mask.shape}"
        )

    if cube_hwc.shape[:2] != mask.shape:
        raise ValueError(
            f"Cube spatial shape {cube_hwc.shape[:2]} "
            f"does not match mask shape {mask.shape}"
        )


def erode_class_mask(
    mask: np.ndarray,
    class_id: int,
    iterations: int = 2
) -> np.ndarray:
    """Remove boundary pixels from a semantic class mask."""

    binary_mask = mask == class_id

    if iterations > 0:
        return binary_erosion(
            binary_mask,
            iterations=iterations
        )

    return binary_mask


def snv_transform(
    X: np.ndarray,
    eps: float = 1e-8
) -> np.ndarray:
    """Apply Standard Normal Variate normalization."""

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            "Expected shape (samples, spectral_bands)."
        )

    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)

    return (X - mean) / np.maximum(std, eps)


class SNVTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible SNV transformer."""

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return snv_transform(X, eps=self.eps)


def make_preprocessing() -> list:
    """Create preprocessing steps for sklearn pipelines."""

    return [
        ("snv", SNVTransformer()),
        ("scaler", StandardScaler())
    ]
