
"""Evaluation utilities for spectral classification."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)


def evaluate_classifier(
    y_true,
    y_pred,
    class_ids
):
    """Calculate classification performance metrics."""

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=class_ids,
                average="weighted",
                zero_division=0
            )
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        )
    }


def get_classification_report(
    y_true,
    y_pred,
    class_ids,
    class_names
):
    """Generate a per-class performance report."""

    return classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )


def get_confusion_matrix(
    y_true,
    y_pred,
    class_ids,
    normalize=None
):
    """Generate a classification confusion matrix."""

    return confusion_matrix(
        y_true,
        y_pred,
        labels=class_ids,
        normalize=normalize
    )


def print_metrics(metrics):
    """Print formatted classification metrics."""

    for name, value in metrics.items():

        label = name.replace("_", " ").title()

        print(f"{label:22s}: {value:.4f}")

class SegmentationMetrics:
    """Accumulate pixel-level segmentation metrics."""

    def __init__(
        self,
        num_classes=7,
        background_id=0
    ):

        self.num_classes = num_classes
        self.background_id = background_id

        self.reset()

    def reset(self):

        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes),
            dtype=np.int64
        )

    def update(self, predictions, targets):
        """Update confusion matrix using a batch."""

        if hasattr(predictions, "detach"):

            predictions = (
                predictions.detach().cpu().numpy()
            )

        if hasattr(targets, "detach"):

            targets = (
                targets.detach().cpu().numpy()
            )

        if predictions.shape != targets.shape:
            raise ValueError(
                "Prediction and target shapes differ."
            )

        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        valid = (
            (targets >= 0)
            & (targets < self.num_classes)
        )

        predictions = predictions[valid]
        targets = targets[valid]

        if (
            np.any(predictions < 0)
            or np.any(predictions >= self.num_classes)
        ):
            raise ValueError("Invalid prediction labels.")

        indices = (
            self.num_classes * targets
            + predictions
        ).astype(np.int64)

        matrix = np.bincount(
            indices,
            minlength=self.num_classes ** 2
        ).reshape(
            self.num_classes,
            self.num_classes
        )

        self.confusion_matrix += matrix

    def compute(self):
        """Calculate dataset-level segmentation metrics."""

        cm = self.confusion_matrix.astype(np.float64)

        tp = np.diag(cm)

        ground_truth = cm.sum(axis=1)
        predicted = cm.sum(axis=0)

        union = (
            ground_truth + predicted - tp
        )

        dice_denominator = (
            ground_truth + predicted
        )

        iou = np.divide(
            tp,
            union,
            out=np.full(self.num_classes, np.nan),
            where=union > 0
        )

        dice = np.divide(
            2 * tp,
            dice_denominator,
            out=np.full(self.num_classes, np.nan),
            where=dice_denominator > 0
        )

        foreground = (
            np.arange(self.num_classes)
            != self.background_id
        )

        pixel_accuracy = (
            tp.sum() / cm.sum()
            if cm.sum() > 0
            else 0.0
        )

        return {
            "pixel_accuracy": float(pixel_accuracy),

            "miou": float(np.nanmean(iou)),

            "foreground_miou": float(
                np.nanmean(iou[foreground])
            ),

            "mean_dice": float(
                np.nanmean(dice)
            ),

            "foreground_dice": float(
                np.nanmean(dice[foreground])
            ),

            "per_class_iou": iou.tolist(),

            "per_class_dice": dice.tolist()
        }
