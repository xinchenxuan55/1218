"""Internal weight-initialization helpers."""

import numpy as np


def _he_initialization(input_size, output_size):
    """Return weights scaled for networks using ReLU activations."""
    if input_size <= 0 or output_size <= 0:
        raise ValueError("layer dimensions must be positive integers")
    return np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)


def _xavier_initialization(input_size, output_size):
    """Return weights scaled for smoother activation functions."""
    if input_size <= 0 or output_size <= 0:
        raise ValueError("layer dimensions must be positive integers")
    return np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size)
