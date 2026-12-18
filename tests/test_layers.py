import numpy as np
import pytest

from simple_nn_utseus.layers import Dense, Layer, ReLU, Sigmoid


def test_base_layer_passes_values_and_gradients_through():
    layer = Layer()
    values = np.array([[1.0, 2.0]])

    assert layer.forward(values) is values
    assert layer.backward(values) is values


def test_dense_initialization_and_forward_shape():
    np.random.seed(42)
    layer = Dense(10, 5, learning_rate=0.01)
    first_weights = layer.weights.copy()
    np.random.seed(42)
    other_layer = Dense(10, 5, learning_rate=0.01)
    output = layer.forward(np.ones((3, 10)))

    assert layer.weights.shape == (10, 5)
    assert layer.biases.shape == (5,)
    assert output.shape == (3, 5)
    assert np.allclose(layer.weights, other_layer.weights)
    assert np.allclose(first_weights, layer.weights)


def test_dense_backward_computes_gradient_and_updates_parameters():
    np.random.seed(7)
    layer = Dense(2, 2, learning_rate=0.1)
    layer.weights = np.array([[1.0, 2.0], [3.0, 4.0]])
    layer.biases = np.array([0.5, -0.5])
    inputs = np.array([[1.0, 2.0], [3.0, 4.0]])
    upstream = np.array([[0.2, -0.1], [0.3, 0.4]])
    old_weights = layer.weights.copy()
    old_biases = layer.biases.copy()

    layer.forward(inputs)
    input_gradient = layer.backward(upstream)

    expected_input_gradient = upstream @ old_weights.T
    expected_weight_gradient = inputs.T @ upstream
    expected_bias_gradient = upstream.sum(axis=0)
    assert np.allclose(input_gradient, expected_input_gradient)
    assert np.allclose(layer.weights, old_weights - 0.1 * expected_weight_gradient)
    assert np.allclose(layer.biases, old_biases - 0.1 * expected_bias_gradient)


def test_dense_rejects_invalid_shapes_and_operation_order():
    layer = Dense(2, 1)

    with pytest.raises(RuntimeError, match="forward"):
        layer.backward(np.zeros((1, 1)))
    with pytest.raises(ValueError, match="shape"):
        layer.forward(np.zeros((4, 3)))

    layer.forward(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        layer.backward(np.zeros((2, 2)))


def test_relu_forward_and_backward():
    layer = ReLU()
    inputs = np.array([[-1.0, 0.0, 2.0]])
    output = layer.forward(inputs)
    gradient = layer.backward(np.ones_like(inputs))

    assert np.array_equal(output, np.array([[0.0, 0.0, 2.0]]))
    assert np.array_equal(gradient, np.array([[0.0, 0.0, 1.0]]))


def test_sigmoid_is_stable_for_extreme_values():
    layer = Sigmoid()
    inputs = np.array([[-1000.0, 0.0, 1000.0]])
    output = layer.forward(inputs)
    gradient = layer.backward(np.ones_like(inputs))

    assert np.all(np.isfinite(output))
    assert np.allclose(output, np.array([[0.0, 0.5, 1.0]]))
    assert np.allclose(gradient, np.array([[0.0, 0.25, 0.0]]))
