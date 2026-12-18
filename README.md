# simple_nn_utseus

![Tests](https://github.com/xinchenxuan55/1218/actions/workflows/test.yml/badge.svg)

`simple_nn_utseus` is a small educational neural-network package built from
scratch with NumPy. It turns a single training script into an installable
Python package with a documented public API, focused subpackages, tests, and
modern packaging metadata.

## Features

- CSV loading for the MNIST label-and-pixel format
- `Layer`, `Dense`, `ReLU`, and `Sigmoid` layers
- numerically stable softmax and softmax cross-entropy
- forward pass, prediction, single-step training, and full-batch training
- reproducible random seeds and architecture summaries
- a `py.typed` marker for type-checker discovery

## Install

For local development, install the package in editable mode:

```bash
python -m pip install -e ".[dev]"
```

Editable installation links the environment to this source tree, so code
changes take effect without reinstalling.

## Quick start

```python
import numpy as np

from simple_nn_utseus import Dense, ReLU, predict, set_random_seed, train

set_random_seed(42)
features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
labels = np.array([0, 1, 1, 0])

network = [
    Dense(2, 8, learning_rate=0.05),
    ReLU(),
    Dense(8, 2, learning_rate=0.05),
]

for _ in range(100):
    loss = train(network, features, labels)

predictions = predict(network, features)
print(loss, predictions)
```

Load the course MNIST CSV files and build a larger network:

```python
from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    print_network_architecture,
    train_network,
)

X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
    "mnist_train.csv",
    "mnist_test.csv",
    val_split=0.1,
)

network = [
    Dense(784, 128, learning_rate=0.1),
    ReLU(),
    Dense(128, 64, learning_rate=0.1),
    ReLU(),
    Dense(64, 10, learning_rate=0.1),
]

print_network_architecture(network)
train_network(network, X_train, y_train, X_val, y_val, num_epochs=10)
```

## Public API

The top-level package exports the commonly used interface:

```python
from simple_nn_utseus import (
    Dense,
    Layer,
    ReLU,
    Sigmoid,
    forward,
    load_mnist_from_csv,
    predict,
    print_network_architecture,
    set_random_seed,
    softmax,
    softmax_crossentropy_with_logits,
    train,
    train_network,
)
```

The subpackages can also be imported directly:

```python
from simple_nn_utseus.data import load_mnist_from_csv
from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.losses import softmax
from simple_nn_utseus.training import predict, train
```

Modules whose names begin with `_` are internal implementation details and are
not included in the public `__all__` lists.

## Package layout

```text
simple_nn_utseus/
├── simple_nn_utseus/
│   ├── data/
│   ├── layers/
│   ├── losses/
│   ├── training/
│   └── utils/
├── tests/
├── examples/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Test and build

```bash
python -m pytest -v
python -m build
python -m twine check dist/*
```

The build command creates a source distribution and a wheel in `dist/`.

## License

MIT
