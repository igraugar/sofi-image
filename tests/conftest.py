"""Shared fixtures of the test suite.

The synthetic problem is built so that its answer is known. An image belongs to
class ``high`` when the left half of it is bright, and the model reads exactly
that, so the evidence for a prediction lies in the left half alone. Images are
small, which keeps the whole suite fast.
"""

import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

SIZE = 24


class HalfBrightnessModel:
    """Two classes, ``high`` growing with the brightness of the left half."""

    classes_ = ["low", "high"]

    def predict_proba(self, X):
        batch = np.asarray(X, dtype=float)
        if batch.ndim == 2:  # flattened rows of single channel images
            batch = batch.reshape(len(batch), SIZE, SIZE, -1)
        left = batch[:, :, : batch.shape[2] // 2, :].mean(axis=(1, 2, 3))
        p = 1.0 / (1.0 + np.exp(-25.0 * (left - 0.5)))
        return np.c_[1.0 - p, p]


def make_images(n=60, seed=0, channels=1):
    """Balanced images, bright on the left for ``high`` and dark for ``low``."""
    rng = np.random.default_rng(seed)
    y = np.array(["low", "high"] * (n // 2))
    X = rng.uniform(0.2, 0.8, size=(n, SIZE, SIZE, channels))
    left = np.where(y == "high", 0.7, 0.3)[:, None, None, None]
    X[:, :, : SIZE // 2, :] = left + rng.uniform(-0.1, 0.1, size=(n, SIZE, SIZE // 2, channels))
    return X, y


@pytest.fixture
def data():
    return make_images()


@pytest.fixture
def model():
    return HalfBrightnessModel()


@pytest.fixture
def high_image(data):
    X, y = data
    return X[np.flatnonzero(y == "high")[0]]


@pytest.fixture
def explainer_factory(data, model):
    from sofiimg import SOFIExplainer

    X, y = data

    def build(**options):
        settings = dict(
            classes=["low", "high"],
            segmentation_params={"n_segments": 12, "compactness": 0.2},
            max_iterations=25,
            random_state=0,
            verbose=False,
        )
        settings.update(options)
        return SOFIExplainer(model, X, y, **settings)

    return build


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture
def no_warnings():
    """Fail the test on any warning raised inside the block."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield
