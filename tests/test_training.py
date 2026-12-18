import numpy as np
import pytest

from simple_nn_utseus import Dense, ReLU, forward, predict, set_random_seed, train, train_network


def test_forward_pass_returns_activation_per_layer():
    set_random_seed(1)
    network = [Dense(4, 3), ReLU(), Dense(3, 2)]
    activations = forward(network, np.ones((5, 4)))

    assert len(activations) == 3
    assert activations[-1].shape == (5, 2)


def test_predict_returns_valid_class_indices():
    set_random_seed(2)
    network = [Dense(4, 3), ReLU(), Dense(3, 2)]
    predictions = predict(network, np.random.randn(8, 4))

    assert predictions.shape == (8,)
    assert np.issubdtype(predictions.dtype, np.integer)
    assert set(predictions).issubset({0, 1})


def test_training_reduces_loss():
    set_random_seed(42)
    network = [Dense(10, 10, learning_rate=0.1)]
    features = np.eye(10)
    labels = np.arange(10)

    losses = [train(network, features, labels) for _ in range(100)]

    assert losses[-1] < losses[0]


def test_train_network_prints_metrics(capsys):
    set_random_seed(42)
    network = [Dense(2, 2, learning_rate=0.05)]
    features = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1])

    result = train_network(
        network,
        features,
        labels,
        features,
        labels,
        num_epochs=2,
    )
    output = capsys.readouterr().out

    assert result is None
    assert "Training on 2 examples" in output
    assert "Epoch 1/2" in output
    assert "Val Acc" in output


def test_training_validates_empty_network_and_epochs():
    with pytest.raises(ValueError, match="network"):
        forward([], np.ones((1, 1)))
    with pytest.raises(TypeError, match="integer"):
        train_network([], [], [], [], [], num_epochs=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        train_network([], [], [], [], [], num_epochs=-1)
