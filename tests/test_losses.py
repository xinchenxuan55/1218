import numpy as np
import pytest

from simple_nn_utseus.losses import softmax, softmax_crossentropy_with_logits


def test_softmax_returns_probabilities_with_stable_extreme_values():
    logits = np.array([[1000.0, 1001.0], [-1000.0, -1000.0]])
    probabilities = softmax(logits)

    assert probabilities.shape == logits.shape
    assert np.all(np.isfinite(probabilities))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[0, 1] > probabilities[0, 0]
    assert np.allclose(probabilities[1], [0.5, 0.5])


def test_crossentropy_loss_and_gradient_for_uniform_logits():
    logits = np.zeros((3, 4))
    labels = np.array([0, 1, 2])
    loss, gradient = softmax_crossentropy_with_logits(logits, labels)

    assert loss == pytest.approx(np.log(4.0))
    assert gradient.shape == logits.shape
    assert np.allclose(gradient.sum(axis=1), 0.0)


def test_crossentropy_rewards_confident_correct_predictions():
    confident_correct, _ = softmax_crossentropy_with_logits(
        np.array([[8.0, 0.0], [0.0, 8.0]]),
        np.array([0, 1]),
    )
    confident_wrong, _ = softmax_crossentropy_with_logits(
        np.array([[8.0, 0.0], [0.0, 8.0]]),
        np.array([1, 0]),
    )

    assert confident_correct < confident_wrong


@pytest.mark.parametrize(
    ("logits", "labels", "message"),
    [
        (np.array([1.0, 2.0]), np.array([0]), "two-dimensional"),
        (np.zeros((2, 2)), np.array([0]), "one value"),
        (np.zeros((2, 2)), np.array([0, 2]), "between"),
        (np.zeros((2, 2)), np.array([0.0, 1.0]), "integer"),
    ],
)
def test_crossentropy_rejects_invalid_inputs(logits, labels, message):
    with pytest.raises(ValueError, match=message):
        softmax_crossentropy_with_logits(logits, labels)
