import simple_nn_utseus
import simple_nn_utseus.data as data
import simple_nn_utseus.layers as layers
import simple_nn_utseus.losses as losses
import simple_nn_utseus.training as training
import simple_nn_utseus.utils as utils


def test_package_metadata_and_top_level_exports():
    assert simple_nn_utseus.__version__ == "0.1.0"
    for name in simple_nn_utseus.__all__:
        assert hasattr(simple_nn_utseus, name)
    assert "Dense" in simple_nn_utseus.__all__
    assert "load_mnist_from_csv" in simple_nn_utseus.__all__


def test_subpackages_export_only_documented_public_names():
    assert data.__all__ == ["load_mnist_from_csv"]
    assert layers.__all__ == ["Layer", "Dense", "ReLU", "Sigmoid"]
    assert losses.__all__ == ["softmax_crossentropy_with_logits", "softmax"]
    assert training.__all__ == ["forward", "predict", "train", "train_network"]
    assert utils.__all__ == ["set_random_seed", "print_network_architecture"]


def test_star_imports_follow_all():
    namespace = {}
    exec("from simple_nn_utseus.layers import *", namespace)
    exported = {name for name in namespace if not name.startswith("__")}
    assert exported == set(layers.__all__)
