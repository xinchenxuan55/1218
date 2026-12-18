"""Fully connected layer trained with gradient descent."""

import numpy as np

from ._utils import _he_initialization
from .base import Layer


class Dense(Layer):
    """A fully connected layer with learnable weights and biases."""

    def __init__(self, input_units, output_units, learning_rate=0.1):
        if input_units <= 0 or output_units <= 0:
            raise ValueError("input_units and output_units must be positive")
        if learning_rate < 0:
            raise ValueError("learning_rate must be non-negative")

        self.learning_rate = float(learning_rate)
        self.weights = _he_initialization(input_units, output_units)
        self.biases = np.zeros(output_units)
        self.input = None

    def forward(self, input):
        """Compute ``input @ weights + biases``."""
        input = np.asarray(input, dtype=float)
        if input.ndim != 2 or input.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"expected input with shape (batch_size, {self.weights.shape[0]})"
            )

        self.input = input
        return np.dot(input, self.weights) + self.biases

    def backward(self, grad_output):
        """Update parameters and return the gradient with respect to the input."""
        if self.input is None:
            raise RuntimeError("forward must be called before backward")

        grad_output = np.asarray(grad_output, dtype=float)
        expected_shape = (self.input.shape[0], self.weights.shape[1])
        if grad_output.shape != expected_shape:
            raise ValueError(f"grad_output must have shape {expected_shape}")

        grad_weights = np.dot(self.input.T, grad_output)
        grad_biases = np.sum(grad_output, axis=0)
        grad_input = np.dot(grad_output, self.weights.T)

        self.weights -= self.learning_rate * grad_weights
        self.biases -= self.learning_rate * grad_biases
        return grad_input
