"""Activation-function layers."""

import numpy as np

from .base import Layer


class ReLU(Layer):
    """Rectified linear unit: ``max(0, x)``."""

    def __init__(self):
        self.input = None

    def forward(self, input):
        """Apply ReLU and remember the input needed for backpropagation."""
        self.input = np.asarray(input, dtype=float)
        return np.maximum(0.0, self.input)

    def backward(self, grad_output):
        """Pass gradients through where the original input was positive."""
        if self.input is None:
            raise RuntimeError("forward must be called before backward")
        return np.asarray(grad_output, dtype=float) * (self.input > 0)


class Sigmoid(Layer):
    """Numerically stable logistic sigmoid activation."""

    def __init__(self):
        self.output = None

    def forward(self, input):
        """Return element-wise sigmoid values."""
        input = np.clip(np.asarray(input, dtype=float), -500.0, 500.0)
        self.output = 1.0 / (1.0 + np.exp(-input))
        return self.output

    def backward(self, grad_output):
        """Multiply upstream gradients by ``sigmoid(x) * (1 - sigmoid(x))``."""
        if self.output is None:
            raise RuntimeError("forward must be called before backward")
        return np.asarray(grad_output, dtype=float) * self.output * (1.0 - self.output)
