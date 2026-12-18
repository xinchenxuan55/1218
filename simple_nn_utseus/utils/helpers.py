"""General helpers for reproducibility and architecture display."""

import numpy as np


def set_random_seed(seed=42):
    """Seed NumPy's legacy random generator used for weight initialization."""
    np.random.seed(seed)


def print_network_architecture(network):
    """Print a concise summary of a sequence of layer objects."""
    print("Network Architecture:")
    print("-" * 50)
    for index, layer in enumerate(network):
        layer_type = layer.__class__.__name__
        if hasattr(layer, "weights"):
            rows, columns = layer.weights.shape
            print(f"Layer {index}: {layer_type:15} ({rows} -> {columns})")
        else:
            print(f"Layer {index}: {layer_type:15}")
    print("-" * 50)
