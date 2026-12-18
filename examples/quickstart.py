"""Train a tiny network on linearly separable synthetic data."""

import numpy as np

from simple_nn_utseus import Dense, ReLU, predict, set_random_seed, train


def main():
    set_random_seed(42)
    class_zero = np.random.normal(loc=-1.0, scale=0.3, size=(20, 2))
    class_one = np.random.normal(loc=1.0, scale=0.3, size=(20, 2))
    features = np.vstack([class_zero, class_one])
    labels = np.array([0] * 20 + [1] * 20)
    network = [
        Dense(2, 8, learning_rate=0.05),
        ReLU(),
        Dense(8, 2, learning_rate=0.05),
    ]

    for epoch in range(150):
        loss = train(network, features, labels)
        if epoch in {0, 49, 99, 149}:
            accuracy = np.mean(predict(network, features) == labels)
            print(f"Epoch {epoch + 1:3d}: loss={loss:.4f}, accuracy={accuracy:.2%}")


if __name__ == "__main__":
    main()
