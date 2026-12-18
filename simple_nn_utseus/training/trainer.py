"""Forward propagation, prediction, and gradient-descent training."""

import operator

import numpy as np

from ..losses import softmax_crossentropy_with_logits
from ._metrics import _compute_accuracy


def forward(network, X):
    """Return every layer activation produced by a forward pass."""
    network = list(network)
    if not network:
        raise ValueError("network must contain at least one layer")

    activations = []
    current = X
    for layer in network:
        current = layer.forward(current)
        activations.append(current)
    return activations


def predict(network, X):
    """Return the highest-scoring class index for each input row."""
    logits = forward(network, X)[-1]
    if np.asarray(logits).ndim != 2:
        raise ValueError("the final network layer must return a two-dimensional batch")
    return np.argmax(logits, axis=1)


def train(network, X, y):
    """Perform one full-batch gradient-descent update and return the loss."""
    network = list(network)
    if not network:
        raise ValueError("network must contain at least one layer")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty two-dimensional array")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one label per sample in X")

    logits = forward(network, X)[-1]
    loss, grad_output = softmax_crossentropy_with_logits(logits, y)

    for layer in reversed(network):
        grad_output = layer.backward(grad_output)
    return loss


def train_network(
    network,
    X_train,
    y_train,
    X_val,
    y_val,
    num_epochs=200,
):
    """Train a network with full-batch gradient descent and print epoch metrics."""
    try:
        num_epochs = operator.index(num_epochs)
    except TypeError as exc:
        raise TypeError("num_epochs must be an integer") from exc
    if num_epochs < 0:
        raise ValueError("num_epochs must be non-negative")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must contain the same number of samples")
    if len(X_val) != len(y_val):
        raise ValueError("X_val and y_val must contain the same number of samples")

    print(f"Training on {len(X_train)} examples using Gradient Descent")
    for epoch in range(num_epochs):
        loss = train(network, X_train, y_train)
        train_accuracy = _compute_accuracy(predict(network, X_train), y_train)

        message = (
            f"Epoch {epoch + 1}/{num_epochs} - "
            f"Loss: {loss:.4f}, Train Acc: {train_accuracy:.4f}"
        )
        if len(X_val):
            val_accuracy = _compute_accuracy(predict(network, X_val), y_val)
            message += f", Val Acc: {val_accuracy:.4f}"
        print(message)
