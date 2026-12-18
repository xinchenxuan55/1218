"""A small educational neural-network package implemented with NumPy."""

__version__ = "0.1.0"
__author__ = "xinchenxuan55"

from .data import load_mnist_from_csv
from .layers import Dense, Layer, ReLU, Sigmoid
from .losses import softmax, softmax_crossentropy_with_logits
from .training import forward, predict, train, train_network
from .utils import print_network_architecture, set_random_seed

__all__ = [
    "load_mnist_from_csv",
    "Layer",
    "Dense",
    "ReLU",
    "Sigmoid",
    "softmax_crossentropy_with_logits",
    "softmax",
    "forward",
    "predict",
    "train",
    "train_network",
    "set_random_seed",
    "print_network_architecture",
]
