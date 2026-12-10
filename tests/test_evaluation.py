
"""Unit tests for classification and segmentation metrics."""

import numpy as np
import pytest

from src.evaluation import (
    evaluate_classifier,
    SegmentationMetrics
)


def test_perfect_classification():

    targets = np.array([1, 2, 3, 1, 2, 3])

    predictions = targets.copy()

    scores = evaluate_classifier(
        targets,
        predictions,
        class_ids=[1, 2, 3]
    )

    assert scores["accuracy"] == pytest.approx(1.0)

    assert scores["macro_f1"] == pytest.approx(1.0)

    assert scores["balanced_accuracy"] == pytest.approx(1.0)


def test_perfect_segmentation():

    targets = np.array([
        [0, 1, 2],
        [0, 1, 2]
    ])

    metrics = SegmentationMetrics(
        num_classes=3
    )

    metrics.update(
        targets.copy(),
        targets
    )

    scores = metrics.compute()

    assert scores["pixel_accuracy"] == pytest.approx(1.0)

    assert scores["foreground_miou"] == pytest.approx(1.0)

    assert scores["foreground_dice"] == pytest.approx(1.0)


def test_known_segmentation_result():

    targets = np.array([
        [0, 1],
        [1, 2]
    ])

    predictions = np.array([
        [0, 1],
        [2, 2]
    ])

    metrics = SegmentationMetrics(
        num_classes=3
    )

    metrics.update(
        predictions,
        targets
    )

    scores = metrics.compute()

    assert scores["pixel_accuracy"] == pytest.approx(0.75)

    assert scores["foreground_miou"] == pytest.approx(0.5)

    assert scores["foreground_dice"] == pytest.approx(2 / 3)


def test_metric_accumulation():

    metrics = SegmentationMetrics(
        num_classes=3
    )

    targets = np.array([0, 1, 2])

    metrics.update(targets, targets)
    metrics.update(targets, targets)

    assert metrics.confusion_matrix.sum() == 6

    assert metrics.compute()["miou"] == pytest.approx(1.0)


def test_metric_reset():

    metrics = SegmentationMetrics(
        num_classes=3
    )

    targets = np.array([0, 1, 2])

    metrics.update(targets, targets)

    metrics.reset()

    assert metrics.confusion_matrix.sum() == 0


def test_invalid_prediction_shape():

    metrics = SegmentationMetrics(
        num_classes=3
    )

    with pytest.raises(ValueError):

        metrics.update(
            np.zeros((4, 4)),
            np.zeros((8, 8))
        )


def test_invalid_prediction_labels():

    metrics = SegmentationMetrics(
        num_classes=3
    )

    with pytest.raises(ValueError):

        metrics.update(
            np.array([0, 1, 5]),
            np.array([0, 1, 2])
        )
