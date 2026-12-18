"""Internal classification metrics."""

import numpy as np


def _compute_accuracy(predictions, labels):
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if predictions.shape != labels.shape:
        raise ValueError("predictions and labels must have the same shape")
    return float(np.mean(predictions == labels)) if labels.size else 0.0


def _compute_confusion_matrix(predictions, labels, num_classes):
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if predictions.shape != labels.shape or predictions.ndim != 1:
        raise ValueError("predictions and labels must be one-dimensional and aligned")

    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted_label in zip(labels, predictions):
        if not (0 <= true_label < num_classes and 0 <= predicted_label < num_classes):
            raise ValueError("labels are outside the configured class range")
        matrix[true_label, predicted_label] += 1
    return matrix
