"""Paths the other tests do not reach, each checked for its result."""

import numpy as np
import pytest

from conftest import SIZE
from sofiimg import SOFIExplainer, select_reliable_instances
from sofiimg.model import ClassifierWrapper
from sofiimg.perturbation import PerturbationContext, make_perturbation
from sofiimg.search import hill_climbing
from sofiimg.segmentation import Segmentation, slic_segmentation


def test_restarts_are_used_and_keep_the_best(explainer_factory, high_image):
    objective, _ = explainer_factory(marginalization="lowneg").build_objective(high_image)
    start = list(range(objective.n_segments))
    result = hill_climbing(objective.n_segments, objective.evaluate, start, max_iterations=60,
                           patience=3, n_restarts=3, rng=np.random.default_rng(0))
    assert result["n_restarts_used"] >= 1
    assert any(record["restart"] for record in result["history"])
    assert result["evaluation"].ds == pytest.approx(max(r["best_ds"] for r in result["history"]))


def test_initializations_and_their_refusals(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="lowneg", max_iterations=0)
    greedy = explainer.explain(high_image, initialization="greedy")
    sequential = explainer.explain(high_image, initialization="sequential")
    explicit = explainer.explain(high_image, initialization=list(reversed(greedy.order)))
    assert explicit.order == list(reversed(greedy.order))
    assert sorted(sequential.order) == sorted(greedy.order)
    random_start = explainer.explain(high_image, initialization="random")
    assert sorted(random_start.order) == sorted(greedy.order)
    with pytest.raises(ValueError, match="initialization must be"):
        explainer.explain(high_image, initialization="best")
    with pytest.raises(ValueError, match="permutation"):
        explainer.explain(high_image, initialization=[0])


def test_taper_blends_toward_the_border_and_replaces_the_core(data, model, high_image):
    X, y = data
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    square = np.full((SIZE, SIZE), -1)
    square[4:20, 4:20] = 0
    seg = Segmentation(square)
    context = PerturbationContext(instance=high_image, label=1, wrapper=wrapper, X_train=X, y_train=y,
                                  rng=np.random.default_rng(0), segmentation=seg)
    operator = make_perturbation(0.0, taper=3).fit(context)
    work = high_image.copy()
    operator.apply(work, seg[0])
    assert np.allclose(work[10:14, 10:14], 0.0)
    border = work[4, 10, 0]
    assert 0.0 < border < high_image[4, 10, 0]


def test_background_can_exclude_the_explained_class(data, model, high_image):
    X, y = data
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    context = PerturbationContext(instance=high_image, label=1, wrapper=wrapper, X_train=X, y_train=y,
                                  rng=np.random.default_rng(0))
    operator = make_perturbation("background", exclude_label=True, n_replicas=5).fit(context)
    for image in operator.pool_:
        assert y[np.argmin(np.abs(X - image).sum(axis=(1, 2, 3)))] == "low"
    assert operator.class_directed


def test_lowneg_with_an_explicit_reference(data, model, high_image):
    X, y = data
    wrapper = ClassifierWrapper(model).calibrate(X[:2])
    context = PerturbationContext(instance=high_image, label=1, wrapper=wrapper, X_train=X, y_train=None,
                                  rng=np.random.default_rng(0))
    reference = X[np.flatnonzero(y == "low")[0]]
    operator = make_perturbation("lowneg", reference=reference).fit(context)
    np.testing.assert_array_equal(operator.template_, reference)
    with pytest.raises(ValueError, match="Both must agree"):
        make_perturbation("lowneg", reference=reference[:10]).fit(context)


def test_output_fn_by_name_and_as_a_callable(data, model):
    X, _ = data

    class Named:
        classes_ = ["low", "high"]

        def scores(self, batch):
            return model.predict_proba(batch)

    by_name = ClassifierWrapper(Named(), output_fn="scores").calibrate(X[:2])
    by_call = ClassifierWrapper(None or model, output_fn=lambda b: model.predict_proba(b)).calibrate(X[:2])
    np.testing.assert_allclose(by_name.predict_proba(X), by_call.predict_proba(X))
    with pytest.raises(TypeError, match="no callable attribute"):
        ClassifierWrapper(Named(), output_fn="missing")
    with pytest.raises(TypeError, match="A fitted model is required"):
        ClassifierWrapper(None)


def test_select_reliable_instances_keeps_correct_predictions(data, model):
    X, y = data
    flipped = y.copy()
    flipped[:4] = np.where(flipped[:4] == "low", "high", "low")
    kept, mask = select_reliable_instances(model, X, flipped, return_mask=True)
    assert mask.sum() == len(X) - 4 and len(kept) == len(X) - 4
    with pytest.raises(ValueError, match="name no class"):
        select_reliable_instances(model, X, np.where(y == "low", "LOW", y))


def test_inspect_prints_and_draws(explainer_factory, high_image, capsys):
    facts = explainer_factory().inspect(high_image, true_label="high", plot=True, printout=True)
    printed = capsys.readouterr().out
    assert facts and printed.strip()


def test_studies_draw_their_figures(explainer_factory, high_image):
    from sofiimg import Experiment

    study = Experiment(explainer_factory(max_iterations=5), random_state=0)
    study.segment_counts(high_image, [6, 12], plot=True)
    study.operators(high_image, ["mean", "lowneg"], plot=True)
    study.segmentation_grid(high_image, counts=(6, 12))


def test_progress_bars_run(explainer_factory, high_image):
    explainer = explainer_factory(max_iterations=5, progress=True)
    assert explainer.explain(high_image, verbose=True).n_segments > 0


def test_color_images_flow_through_the_pipeline():
    from conftest import HalfBrightnessModel, make_images

    X, y = make_images(n=30, channels=3)
    explainer = SOFIExplainer(HalfBrightnessModel(), X, y, classes=["low", "high"], marginalization="lowneg",
                              segmentation_params={"n_segments": 10, "compactness": 0.2},
                              max_iterations=10, random_state=0, verbose=False)
    explanation = explainer.explain(X[np.flatnonzero(y == "high")[0]])
    assert explanation.n_segments > 0
    explanation.plot_explanation()
    seg = slic_segmentation(X[0], n_segments=10, compactness=10.0, convert2lab=True)
    assert seg.n_segments > 0
