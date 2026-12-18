"""Internal preprocessing helpers for tabular image data."""

import numpy as np


def _normalize_images(images):
    """Scale uint8-style image values to the [0, 1] range."""
    return np.asarray(images, dtype=np.float32) / np.float32(255.0)


def _create_validation_split(X, y, val_split=0.1, seed=42):
    """Create deterministic train/validation arrays without changing global RNG state."""
    if not 0.0 <= val_split <= 1.0:
        raise ValueError("val_split must be between 0 and 1")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    n_val = int(len(X) * val_split)
    val_indices = np.sort(indices[:n_val])
    train_indices = np.sort(indices[n_val:])

    return (
        X[train_indices],
        y[train_indices],
        X[val_indices],
        y[val_indices],
    )
