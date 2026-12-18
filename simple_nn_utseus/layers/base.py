"""Base layer interface."""


class Layer:
    """Base class for neural-network layers."""

    def forward(self, input):
        """Return the layer output for ``input``."""
        return input

    def backward(self, grad_output):
        """Return the gradient with respect to the layer input."""
        return grad_output
