from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simple_nn_utseus.data import load_mnist_from_csv


def _write_mnist_csv(path, row_count, start_label, header):
    labels = (np.arange(row_count) + start_label) % 10
    pixels = np.arange(row_count * 784, dtype=np.int32).reshape(row_count, 784)
    pixels = pixels % 256
    frame = pd.DataFrame(np.column_stack([labels, pixels]))
    if header:
        frame.columns = ["label", *[f"pixel_{i}" for i in range(784)]]
    frame.to_csv(path, index=False, header=header)


def _make_dataset(tmp_path, train_count=100, test_count=20):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    _write_mnist_csv(train_path, train_count, 0, header=True)
    _write_mnist_csv(test_path, test_count, 3, header=False)
    return train_path, test_path


def test_load_mnist_with_and_without_csv_headers(tmp_path):
    train_path, test_path = _make_dataset(tmp_path)
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        train_path,
        test_path,
        val_split=0.2,
    )

    assert X_train.shape == (80, 784)
    assert X_val.shape == (20, 784)
    assert X_test.shape == (20, 784)
    assert y_train.shape == (80,)
    assert y_val.shape == (20,)
    assert y_test.shape == (20,)
    assert X_train.dtype == np.float32
    assert X_train.min() >= 0.0
    assert X_train.max() <= 1.0
    assert np.array_equal(y_test[:3], np.array([3, 4, 5]))


def test_validation_split_is_deterministic_and_does_not_change_global_rng(tmp_path):
    train_path, test_path = _make_dataset(tmp_path)
    np.random.seed(123)
    first_expected = np.random.random()
    np.random.seed(123)

    first = load_mnist_from_csv(train_path, test_path, val_split=0.2, seed=7)
    after_loader = np.random.random()
    second = load_mnist_from_csv(train_path, test_path, val_split=0.2, seed=7)

    assert after_loader == pytest.approx(first_expected)
    for first_array, second_array in zip(first, second):
        assert np.array_equal(first_array, second_array)


def test_loader_reports_missing_or_invalid_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mnist_from_csv(tmp_path / "missing.csv", tmp_path / "test.csv")

    bad_path = tmp_path / "bad.csv"
    pd.DataFrame({"label": [1], "pixel": [256]}).to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="784"):
        load_mnist_from_csv(bad_path, bad_path)

    out_of_range = tmp_path / "out_of_range.csv"
    frame = pd.DataFrame([[1, *([0] * 783), 256]])
    frame.to_csv(out_of_range, index=False, header=False)
    with pytest.raises(ValueError, match="0-255"):
        load_mnist_from_csv(out_of_range, out_of_range)

    with pytest.raises(ValueError, match="val_split"):
        load_mnist_from_csv(tmp_path / "missing.csv", tmp_path / "test.csv", val_split=-0.1)


def test_empty_train_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(Exception):
        load_mnist_from_csv(path, path)
