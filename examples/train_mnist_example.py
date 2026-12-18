"""Train the packaged network on course MNIST CSV files."""

import argparse

from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    print_network_architecture,
    set_random_seed,
    train_network,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", default="mnist_train.csv")
    parser.add_argument("--test-csv", default="mnist_test.csv")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_random_seed(args.seed)

    X_train, y_train, X_val, y_val, _, _ = load_mnist_from_csv(
        args.train_csv,
        args.test_csv,
        val_split=0.1,
        seed=args.seed,
    )
    network = [
        Dense(784, 128, learning_rate=0.1),
        ReLU(),
        Dense(128, 64, learning_rate=0.1),
        ReLU(),
        Dense(64, 10, learning_rate=0.1),
    ]

    print_network_architecture(network)
    train_network(network, X_train, y_train, X_val, y_val, num_epochs=args.epochs)


if __name__ == "__main__":
    main()
