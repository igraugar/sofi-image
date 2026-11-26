"""Every marginalization operator, its determinism and its refusals."""

import numpy as np
import pytest

from conftest import SIZE, make_images
from sofiimg.model import ClassifierWrapper
from sofiimg.perturbation import (
    CLASS_AGNOSTIC,
    CLASS_DIRECTED,
    PERTURBATIONS,
    InadmissibleOperatorError,
    LowNegPerturbation,
    PerturbationContext,
    make_perturbation,
)
from sofiimg.segmentation import slic_segmentation


def _context(data, model, image, label=1, seed=0, labels=True):
    X, y = data
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    seg = slic_segmentation(image, n_segments=12, compactness=0.2)
    return PerturbationContext(
        instance=image, label=label, wrapper=wrapper, X_train=X,
        y_train=y if labels else None, rng=np.random.default_rng(seed), segmentation=seg,
    ), seg


def test_registry_lists_every_operator_in_one_family():
    assert set(CLASS_AGNOSTIC) | set(CLASS_DIRECTED) == set(PERTURBATIONS)
    assert not set(CLASS_AGNOSTIC) & set(CLASS_DIRECTED)
    for name in CLASS_DIRECTED:
        assert make_perturbation(name).class_directed, name


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_every_operator_is_deterministic_and_fills_only_its_segment(name, data, model, high_image):
    context, seg = _context(data, model, high_image)
    try:
        operator = make_perturbation(name).fit(context)
    except InadmissibleOperatorError:
        pytest.skip(f"{name} has nothing admissible on this image, tested elsewhere")
    segment = seg[0]
    for replica in range(operator.n_replicas):
        first = high_image.copy()
        second = high_image.copy()
        operator.apply(first, segment, replica)
        operator.apply(second, segment, replica)
        np.testing.assert_array_equal(first, second)
        outside = np.ones(high_image.shape[:2], bool)
        outside[segment.rows, segment.cols] = False
        np.testing.assert_array_equal(first[outside], high_image[outside])
        assert np.all(np.isfinite(first))


def test_road_noise_is_fixed_per_segment_and_replica(data, model, high_image):
    context, seg = _context(data, model, high_image)
    operator = make_perturbation("road", noise=0.2, n_replicas=2).fit(context)
    a = operator.replacement(seg[0], 0)
    np.testing.assert_array_equal(a, operator.replacement(seg[0], 0))
    assert not np.array_equal(a, operator.replacement(seg[0], 1))


def test_lowneg_draws_from_another_class_for_large_training_sets(model):
    X, y = make_images(n=600, seed=3)
    image = X[np.flatnonzero(y == "high")[0]]
    for seed in range(20):
        context, _ = _context((X, y), model, image, label=1, seed=seed)
        operator = LowNegPerturbation(max_candidates=200).fit(context)
        source = np.argmin(np.abs(X - operator.template_).sum(axis=(1, 2, 3)))
        assert y[source] == "low"


def test_lowneg_requires_labels_and_enough_candidates(data, model, high_image):
    context, _ = _context(data, model, high_image, labels=False)
    with pytest.raises(ValueError, match="needs training labels"):
        LowNegPerturbation().fit(context)
    context, _ = _context(data, model, high_image)
    with pytest.raises(ValueError, match="fewer than pool_size"):
        LowNegPerturbation(pool_size=500, max_candidates=600).fit(context)
    with pytest.raises(ValueError, match="cannot be smaller"):
        LowNegPerturbation(pool_size=10, max_candidates=5)
    X, y = data
    same = PerturbationContext(instance=high_image, label=1, wrapper=context.wrapper, X_train=X[y == "high"],
                               y_train=y[y == "high"], rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="Every training image belongs"):
        LowNegPerturbation().fit(same)


def test_labels_outside_the_classes_are_refused(data, model, high_image):
    X, y = data
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    bad = np.where(y == "low", "LOW", y)
    context = PerturbationContext(instance=high_image, label=1, wrapper=wrapper, X_train=X,
                                  y_train=bad, rng=np.random.default_rng(0))
    for name in ("lowneg", "opposite_mean", "nearest_unlike"):
        with pytest.raises(ValueError, match="name no class"):
            make_perturbation(name).fit(context)


def test_background_never_shrinks_its_replicas(data, model, high_image):
    context, _ = _context(data, model, high_image)
    with pytest.raises(ValueError, match="replicas"):
        make_perturbation("background", n_replicas=len(data[0]) + 1).fit(context)


def test_constants_refuse_a_channel_mismatch(data, model):
    X, y = data
    color = make_images(n=4, channels=3)[0][0]
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    context = PerturbationContext(instance=color, label=1, wrapper=wrapper, X_train=X, y_train=y,
                                  rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="channels"):
        make_perturbation("mean").fit(context)
    with pytest.raises(ValueError, match="channels"):
        make_perturbation("stable_constant").fit(context)


def test_constant_search_without_admissible_constant_is_inadmissible(data, high_image):
    class AlwaysHigh:
        classes_ = ["low", "high"]

        def predict_proba(self, X):
            n = len(X)
            return np.c_[np.full(n, 0.2), np.full(n, 0.8)]

    context, _ = _context(data, AlwaysHigh(), high_image)
    with pytest.raises(InadmissibleOperatorError):
        make_perturbation("admissible_line_search").fit(context)
    with pytest.raises(InadmissibleOperatorError):
        make_perturbation("stable_constant").fit(context)


def test_stable_constant_keeps_the_lowest_terminal_response(data, model, high_image):
    context, seg = _context(data, model, high_image)
    operator = make_perturbation("stable_constant").fit(context)
    assert operator.terminal_score_ == pytest.approx(operator.terminal_scores_.min())
    assert operator.escaped_


def test_taper_wider_than_a_segment_is_refused(data, model, high_image):
    context, seg = _context(data, model, high_image)
    operator = make_perturbation("mean", taper=SIZE).fit(context)
    with pytest.raises(ValueError, match="taper"):
        operator.check_taper(seg)
    make_perturbation("mean", taper=1).fit(context).check_taper(seg)


def test_unknown_operator_and_argument_are_refused():
    with pytest.raises(ValueError, match="Unknown perturbation"):
        make_perturbation("smudge")
    with pytest.raises(TypeError, match="does not accept"):
        make_perturbation("mean", sigma=3.0)
