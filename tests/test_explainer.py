"""End-to-end explanations, seeds, rescoring and automatic operator selection."""

import numpy as np
import pytest

from sofiimg import SOFIExplainer
from sofiimg.perturbation import InadmissibleOperatorError


def test_explanation_finds_the_evidence_in_the_left_half(explainer_factory, high_image, no_warnings):
    explainer = explainer_factory(marginalization="lowneg", max_iterations=60)
    explanation = explainer.explain(high_image)
    assert explanation.class_name == "high"
    assert explanation.sparsity_point is not None
    named = explanation.segments[: explanation.sparsity_point]
    left = np.mean([s.centroid[1] < 12 for s in named])
    assert left == 1.0
    assert explanation.ds > 0.3
    assert explanation.lerf_sparsity_rate > explanation.sparsity_rate


def test_seed_is_recorded_and_reproduces_the_explanation(explainer_factory, high_image):
    seeded = explainer_factory(marginalization="lowneg")
    first, second = seeded.explain(high_image), seeded.explain(high_image)
    assert first.random_state == second.random_state == 0
    assert first.order == second.order
    unseeded = explainer_factory(marginalization="lowneg", random_state=None)
    found = unseeded.explain(high_image)
    again = unseeded.explain(high_image, random_state=found.random_state)
    assert again.order == found.order and again.ds_raw == pytest.approx(found.ds_raw)


def test_rescoring_with_the_recorded_seed_reproduces_the_score(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="background", random_state=None)
    explanation = explainer.explain(high_image)
    rescored = explainer.score_ranking(high_image, explanation.order, random_state=explanation.random_state)
    assert rescored.ds_raw == pytest.approx(explanation.ds_raw, abs=1e-12)


def test_score_ranking_without_a_segmentation(explainer_factory, high_image):
    explainer = explainer_factory()
    n = explainer.segment(high_image).n_segments
    scored = explainer.score_ranking(high_image, list(range(n)))
    assert scored.n_segments == n and scored.n_iterations == 0
    with pytest.raises(ValueError, match="permutation"):
        explainer.score_ranking(high_image, [0, 0, 1])


def test_invalid_images_and_settings_are_refused(explainer_factory, high_image, data, model):
    explainer = explainer_factory()
    broken = high_image.copy()
    broken[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        explainer.explain(broken)
    with pytest.raises(ValueError, match="shaped"):
        explainer.explain(high_image[:10])
    X, y = data
    with pytest.raises(ValueError, match="must lie in"):
        SOFIExplainer(model, X, y, min_drop=1.5, verbose=False)
    with pytest.raises(ValueError, match="name no class"):
        SOFIExplainer(model, X, np.where(y == "low", "LOW", y), verbose=False)
    with pytest.raises(ValueError, match="names no class"):
        explainer.explain(high_image, label=5)
    coded = SOFIExplainer(model, X, (y == "high").astype(int), classes=["low", "high"],
                          marginalization="lowneg", max_iterations=5, random_state=0, verbose=False)
    named = SOFIExplainer(model, X, y, classes=["low", "high"],
                          marginalization="lowneg", max_iterations=5, random_state=0, verbose=False)
    assert coded.explain(high_image).order == named.explain(high_image).order


def test_auto_selects_an_admissible_operator_and_records_every_trial(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="auto")
    explanation = explainer.explain(high_image)
    trials = explanation.perturbation["trials"]
    assert len(trials) == 7
    assert all({"admissible", "reason"} <= set(t) for t in trials)
    winner = explanation.perturbation["operator"]
    admissible = [t for t in trials if t["admissible"]]
    assert winner in {t["operator"] for t in admissible}
    assert explanation.ds == pytest.approx(max(t["ds"] for t in admissible))


def test_auto_without_admissible_operator_is_an_error(explainer_factory, high_image):
    explainer = explainer_factory(marginalization=["mean", "blur"], min_drop=0.99)
    with pytest.raises(InadmissibleOperatorError, match="No candidate operator is admissible"):
        explainer.explain(high_image)


def test_auto_records_an_inadmissible_operator_and_propagates_other_errors(explainer_factory, high_image, data):
    flat = np.full_like(high_image, 0.75)
    explainer = explainer_factory(marginalization=["segment_mean", "lowneg"])
    explanation = explainer.explain(flat)
    reasons = {t["operator"]: t["reason"] for t in explanation.perturbation["trials"]}
    assert reasons["segment_mean"] == "inadmissible operator"
    unlabeled = SOFIExplainer(explainer.wrapper.model, data[0], classes=["low", "high"],
                              marginalization=["mean", "lowneg"], verbose=False)
    with pytest.raises(ValueError, match="needs training labels"):
        unlabeled.explain(high_image)


def test_explain_batch_returns_one_explanation_per_image(explainer_factory, data):
    X, _ = data
    explanations = explainer_factory(max_iterations=5).explain_batch(X[:3])
    assert len(explanations) == 3
