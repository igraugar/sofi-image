"""The classifier wrapper, its conventions and its refusals."""

import numpy as np
import pytest

from conftest import SIZE, HalfBrightnessModel, make_images
from sofiimg.model import ClassifierWrapper


def test_scikit_style_model_reads_images_first(data, model):
    X, _ = data
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    assert wrapper.input_form_ == "images"
    assert wrapper._channels_first is False
    np.testing.assert_allclose(wrapper.predict_proba(X), model.predict_proba(X))


def test_scikit_learn_estimator_reads_rows_in_channels_last_order():
    linear_model = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    X = rng.random((200, 12, 12, 3))
    y = (X[:, :6, :, 0].mean((1, 2)) > X[:, 6:, :, 2].mean((1, 2))).astype(int)
    clf = linear_model.LogisticRegression(max_iter=2000).fit(X.reshape(len(X), -1), y)
    wrapper = ClassifierWrapper(clf).calibrate(X[:2])
    assert wrapper.input_form_ == "rows"
    assert wrapper._channels_first is False
    np.testing.assert_allclose(
        wrapper.predict_proba(X), clf.predict_proba(X.reshape(len(X), -1)), atol=1e-12
    )


def test_estimator_rejecting_both_forms_is_an_error():
    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("cannot read this")

    with pytest.raises(ValueError, match="both as images"):
        ClassifierWrapper(Broken()).calibrate(np.zeros((2, 4, 4, 1)))


def test_logits_are_detected_and_turned_into_probabilities():
    def logits(batch):
        flat = np.asarray(batch).reshape(len(batch), -1).mean(1)
        return np.c_[-flat * 3, flat * 3]

    wrapper = ClassifierWrapper(logits).calibrate(np.full((2, 4, 4, 1), 0.5))
    proba = wrapper.predict_proba(np.full((3, 4, 4, 1), 0.5))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert wrapper._output == "logits"


def test_declared_probabilities_that_are_not_probabilities_are_refused():
    with pytest.raises(ValueError, match="not a matrix of probabilities"):
        ClassifierWrapper(lambda b: np.c_[np.full(len(b), 3.0), np.full(len(b), 4.0)], output="proba").calibrate(
            np.zeros((2, 4, 4, 1))
        )


def test_class_count_mismatch_is_refused(data, model):
    with pytest.raises(ValueError, match="class labels were declared"):
        ClassifierWrapper(model, classes=["a", "b", "c"]).calibrate(data[0][:2])


def test_single_column_is_refused():
    with pytest.raises(ValueError, match="single column"):
        ClassifierWrapper(lambda b: np.full((len(b), 1), 0.5)).calibrate(np.zeros((2, 4, 4, 1)))


def test_several_outputs_are_refused_and_one_is_accepted():
    two = lambda b: (np.full((len(b), 2), 0.5), np.zeros(len(b)))
    with pytest.raises(ValueError, match="2 outputs"):
        ClassifierWrapper(two).calibrate(np.zeros((2, 4, 4, 1)))
    one = lambda b: [np.full((len(b), 2), 0.5)]
    wrapper = ClassifierWrapper(one).calibrate(np.zeros((2, 4, 4, 1)))
    assert wrapper.n_classes == 2


def test_non_finite_scores_are_refused():
    calls = {"n": 0}

    def flaky(batch):
        calls["n"] += 1
        out = np.full((len(batch), 2), 0.5)
        if calls["n"] > 1:
            out[0, 0] = np.nan
        return out

    wrapper = ClassifierWrapper(flaky).calibrate(np.zeros((2, 4, 4, 1)))
    with pytest.raises(ValueError, match="not finite"):
        wrapper.predict_proba(np.zeros((2, 4, 4, 1)))


def test_layout_is_never_retried():
    def needs_channels_first(batch):
        batch = np.asarray(batch)
        if batch.shape[1] != 3:
            raise ValueError("expected three channels on axis one")
        return np.full((len(batch), 2), 0.5)

    probe = np.zeros((2, 8, 8, 3))
    with pytest.raises(ValueError, match="State channels_first"):
        ClassifierWrapper(needs_channels_first).calibrate(probe)
    wrapper = ClassifierWrapper(needs_channels_first, channels_first=True).calibrate(probe)
    assert wrapper._channels_first is True


def test_label_positions_are_exact(data, model):
    wrapper = ClassifierWrapper(model).calibrate(data[0][:2])
    np.testing.assert_array_equal(wrapper.label_positions(["high", "low", "high"]), [1, 0, 1])
    with pytest.raises(ValueError, match="name no class"):
        wrapper.label_positions(["high", "medium"])


def test_labels_as_names_or_positions_and_ambiguity(data, model):
    wrapper = ClassifierWrapper(model).calibrate(data[0][:2])
    np.testing.assert_array_equal(wrapper.label_positions(np.array([1, 0, 1])), [1, 0, 1])
    np.testing.assert_array_equal(wrapper.label_positions([1.0, 0.0]), [1, 0])
    with pytest.raises(ValueError, match="not integer positions"):
        wrapper.label_positions(np.array([0, 2]))
    reversed_ints = ClassifierWrapper(lambda b: np.full((len(b), 2), 0.5), classes=[1, 0]).calibrate(
        np.zeros((2, 4, 4, 1))
    )
    with pytest.raises(ValueError, match="ambiguous"):
        reversed_ints.label_positions(np.array([0, 1]))
    named_ints = ClassifierWrapper(lambda b: np.full((len(b), 2), 0.5), classes=[3, 7]).calibrate(
        np.zeros((2, 4, 4, 1))
    )
    np.testing.assert_array_equal(named_ints.label_positions(np.array([7, 3])), [1, 0])
    np.testing.assert_array_equal(named_ints.label_positions(np.array([1, 0])), [1, 0])


def test_integer_labels_match_default_classes():
    wrapper = ClassifierWrapper(lambda b: np.full((len(b), 2), 0.5)).calibrate(np.zeros((2, 4, 4, 1)))
    np.testing.assert_array_equal(wrapper.label_positions(np.array([1, 0])), [1, 0])
    with pytest.raises(ValueError):
        wrapper.label_positions(np.array([2]))


def test_batches_are_split_without_changing_the_result(data, model):
    X, _ = data
    whole = ClassifierWrapper(model).calibrate(X[:2]).predict_proba(X)
    split = ClassifierWrapper(model, batch_size=7).calibrate(X[:2]).predict_proba(X)
    np.testing.assert_allclose(whole, split)


def test_pytorch_module_receives_channels_first():
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(25.0))

        def forward(self, x):
            assert x.shape[1] == 1, "channels must come first"
            left = x[:, :, :, : x.shape[3] // 2].mean(dim=(1, 2, 3))
            z = self.scale * (left - 0.5)
            return torch.stack([-z / 2, z / 2], dim=1)

    X, _ = make_images(n=8)
    wrapper = ClassifierWrapper(Net()).calibrate(X[:2])
    assert wrapper.backend == "torch" and wrapper._channels_first is True
    expected = HalfBrightnessModel().predict_proba(X)
    np.testing.assert_allclose(wrapper.predict_proba(X), expected, atol=1e-5)


def test_keras_model_receives_channels_last():
    keras = pytest.importorskip("keras")
    entry = keras.layers.Input((SIZE, SIZE, 1))
    hidden = keras.layers.GlobalAveragePooling2D()(entry)
    model = keras.Model(entry, keras.layers.Dense(2, activation="softmax")(hidden))
    X, _ = make_images(n=6)
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    assert wrapper.backend == "keras" and wrapper._channels_first is False
    np.testing.assert_allclose(wrapper.predict_proba(X), np.asarray(model(X, training=False)), atol=1e-6)
