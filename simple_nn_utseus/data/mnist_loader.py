"""Load MNIST image data stored as label-and-pixel CSV rows."""

from pathlib import Path

import numpy as np
import pandas as pd

from ._preprocessing import _create_validation_split, _normalize_images


def _read_mnist_csv(path):
    """Read one MNIST CSV, accepting both a header row and headerless files."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MNIST CSV file not found: {path}")

    probe = pd.read_csv(path, nrows=0)
    header = 0 if len(probe.columns) and str(probe.columns[0]).strip() == "label" else None
    frame = pd.read_csv(path, header=header)

    if frame.shape[1] != 785:
        raise ValueError(
            f"{path.name} must contain one label column and 784 pixel columns"
        )
    if frame.empty:
        raise ValueError(f"{path.name} does not contain any samples")

    try:
        labels = frame.iloc[:, 0].to_numpy(dtype=np.int64)
        images = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path.name} contains non-numeric data") from exc

    if not np.all((labels >= 0) & (labels <= 9)):
        raise ValueError(f"{path.name} contains labels outside the range 0-9")
    if not np.all(np.isfinite(images)):
        raise ValueError(f"{path.name} contains non-finite pixel values")
    if images.min() < 0 or images.max() > 255:
        raise ValueError(f"{path.name} contains pixel values outside the range 0-255")

    return _normalize_images(images), labels


def load_mnist_from_csv(
    train_csv_path,
    test_csv_path,
    val_split=0.1,
    seed=42,
):
    """Load two MNIST CSV files and create train, validation, and test arrays.

    The first CSV column contains integer labels and the remaining 784 columns
    contain pixel intensities from 0 to 255. Pixels are normalized to [0, 1].
    The validation subset is selected only from the training CSV.

    Returns:
        ``(X_train, y_train, X_val, y_val, X_test, y_test)``
    """
    if not 0.0 <= val_split <= 1.0:
        raise ValueError("val_split must be between 0 and 1")

    X_train_full, y_train_full = _read_mnist_csv(train_csv_path)
    X_test, y_test = _read_mnist_csv(test_csv_path)

    X_train, y_train, X_val, y_val = _create_validation_split(
        X_train_full,
        y_train_full,
        val_split=val_split,
        seed=seed,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test
