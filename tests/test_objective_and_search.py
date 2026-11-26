"""Curves, anchors, sparsity and the search over rankings."""

import numpy as np
import pytest

from sofiimg.objective import curve_auc, degradation_score, modularity_gap
from sofiimg.perturbation import InadmissibleOperatorError
from sofiimg.search import greedy_ranking, hill_climbing


@pytest.fixture
def objective(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="lowneg")
    built, _ = explainer.build_objective(high_image)
    return built


def test_area_and_score_on_known_curves():
    assert curve_auc([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert curve_auc([1.0, 0.0, 0.0]) == pytest.approx(0.25)
    assert degradation_score([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]) == pytest.approx(0.5)


def test_curves_share_their_ends_and_have_one_point_per_step(objective):
    order = objective.greedy_order()
    evaluation = objective.evaluate(order)
    n = objective.n_segments
    assert len(evaluation.morf) == len(evaluation.lerf) == n + 1
    assert evaluation.morf[0] == pytest.approx(evaluation.lerf[0])
    assert evaluation.morf[-1] == pytest.approx(evaluation.lerf[-1])


def test_prefix_reuse_after_a_swap_equals_a_full_evaluation(objective):
    rng = np.random.default_rng(1)
    order = list(rng.permutation(objective.n_segments))
    incumbent = objective.evaluate(order)
    for _ in range(10):
        i, j = sorted(rng.choice(objective.n_segments, 2, replace=False))
        candidate = list(order)
        candidate[i], candidate[j] = candidate[j], candidate[i]
        reused = objective.evaluate(candidate, incumbent, (int(i), int(j)))
        fresh = objective.evaluate(candidate)
        np.testing.assert_allclose(reused.morf, fresh.morf)
        np.testing.assert_allclose(reused.lerf, fresh.lerf)
        np.testing.assert_allclose(reused.morf_proba, fresh.morf_proba)


def test_anchors_are_the_extremes_and_nothing_is_clipped(objective):
    assert objective.anchor_high_ >= objective.baseline_
    reference = objective.normalize(objective.reference_curve_)
    assert max(reference) <= 1.0 + 1e-12 and min(reference) >= -1e-12
    beyond = objective.normalize([objective.anchor_low_ - 0.1])
    assert beyond[0] < 0.0


def test_uninformative_operator_is_inadmissible(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="segment_mean")
    flat = np.full_like(high_image, 0.6)
    with pytest.raises(InadmissibleOperatorError):
        explainer.build_objective(flat)


def test_flip_is_measured_against_the_predicted_class(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="lowneg")
    with pytest.warns(UserWarning, match="not the one the model predicts"):
        tracked, _ = explainer.build_objective(high_image, label=0)
    _, proba = tracked.curve(tracked.greedy_order())
    predicted = proba.argmax(axis=1)
    expected = next((k for k in range(1, len(predicted)) if predicted[k] != predicted[0]), None)
    assert tracked.flip_point(tracked.greedy_order()) == expected
    assert expected != 1 or predicted[1] != predicted[0]


def test_greedy_ranking_is_a_permutation_with_a_falling_start(objective):
    order = greedy_ranking(objective)
    assert sorted(order) == list(range(objective.n_segments))
    curve, _ = objective.curve(order)
    assert curve[1] <= curve[0] + 1e-12


def test_hill_climbing_never_loses_ground_and_is_reproducible(objective):
    start = list(np.random.default_rng(5).permutation(objective.n_segments))
    initial = objective.evaluate(start).ds
    runs = [
        hill_climbing(objective.n_segments, objective.evaluate, start, max_iterations=40,
                      rng=np.random.default_rng(7))
        for _ in range(2)
    ]
    assert runs[0]["evaluation"].ds >= initial - 1e-12
    assert runs[0]["evaluation"].order == runs[1]["evaluation"].order
    best = [record["best_ds"] for record in runs[0]["history"]]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(best, best[1:]))


def test_modularity_gap_is_zero_for_an_additive_model(data):
    from sofiimg import SOFIExplainer
    from sofiimg.segmentation import Segmentation

    class Additive:
        classes_ = ["low", "high"]

        def predict_proba(self, X):
            p = np.clip(np.asarray(X).reshape(len(X), -1).mean(1), 0.0, 1.0)
            return np.c_[1 - p, p]

    X, y = data
    explainer = SOFIExplainer(Additive(), X, y, classes=["low", "high"], marginalization="zero", verbose=False)
    strips = np.repeat(np.arange(4), 6)[None, :].repeat(24, 0)
    objective, _ = explainer.build_objective(X[0], segmentation=Segmentation(strips))
    assert modularity_gap(objective) == pytest.approx(0.0, abs=1e-9)
