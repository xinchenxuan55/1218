"""Numerically stable softmax and cross-entropy implementations."""

import numpy as np


def _validate_logits(logits):
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("logits must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits must contain only finite values")
    return logits


def _validate_labels(labels, batch_size, class_count):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape[0] != batch_size:
        raise ValueError("labels must contain one value per logits row")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must contain integer class indices")
    if np.any(labels < 0) or np.any(labels >= class_count):
        raise ValueError(f"labels must be between 0 and {class_count - 1}")
    return labels.astype(np.int64, copy=False)


def softmax(logits):
    """Return row-wise softmax probabilities for a batch of logits."""
    logits = _validate_logits(logits)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def softmax_crossentropy_with_logits(logits, labels):
    """Return mean cross-entropy loss and its gradient with respect to logits."""
    logits = _validate_logits(logits)
    labels = _validate_labels(labels, logits.shape[0], logits.shape[1])

    probabilities = softmax(logits)
    batch_size = logits.shape[0]
    row_indices = np.arange(batch_size)
    selected_probabilities = np.clip(
        probabilities[row_indices, labels],
        np.finfo(float).tiny,
        1.0,
    )
    loss = -np.mean(np.log(selected_probabilities))

    gradient = probabilities.copy()
    gradient[row_indices, labels] -= 1.0
    gradient /= batch_size
    return float(loss), gradient
