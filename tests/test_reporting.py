"""The explanation object, aggregation, metrics, baselines, studies and figures."""

import numpy as np
import pytest

from conftest import SIZE
from sofiimg import Experiment, aggregate_explanations, rank_biased_overlap, robustness_score
from sofiimg.baselines import compare_rankings, feature_occlusion, ranking_from_scores, segment_scores
from sofiimg.explanation import noise_onset
from sofiimg.segmentation import Segmentation


def _strips(vertical=True):
    labels = np.repeat(np.arange(4), SIZE // 4)
    return labels[None, :].repeat(SIZE, 0) if vertical else labels[:, None].repeat(SIZE, 1)


@pytest.fixture
def explanation(explainer_factory, high_image):
    return explainer_factory(marginalization="lowneg").explain(high_image)


def test_explanation_tables_and_weights_are_consistent(explanation):
    frame = explanation.to_frame()
    assert list(frame["segment"]) == explanation.ranking
    assert list(frame["area"]) == [s.area for s in explanation.segments]
    np.testing.assert_allclose(frame["probability"], explanation.morf_scores_raw[1:])
    weights = explanation.importances
    assert weights.sum() == pytest.approx(1.0)
    assert weights[explanation.order[0]] == weights.max()
    assert set(explanation.statistics) >= {"degradation_score", "sparsity_rate", "random_state"}
    assert "SOFI explanation" in explanation.summary()


def test_noise_onset_on_known_curves():
    assert noise_onset([1.0, 0.5, 0.1, 0.6, 0.9]) == 2
    assert noise_onset([1.0, 0.5, 0.1, 0.1]) is None
    assert noise_onset([1.0, 0.2]) is None


def test_aggregation_compares_the_partitions(explainer_factory, data):
    X, y = data
    highs = X[np.flatnonzero(y == "high")[:3]]
    explainer = explainer_factory(max_iterations=5)
    vertical = [explainer.explain(x, segmentation=Segmentation(_strips())) for x in highs[:2]]
    horizontal = explainer.explain(highs[2], segmentation=Segmentation(_strips(False)))
    with pytest.raises(ValueError, match="do not share a segmentation"):
        aggregate_explanations(vertical + [horizontal])
    table = aggregate_explanations(vertical)
    assert len(table) == 4 and table["mean_rank"].is_monotonic_increasing


def test_rank_biased_overlap_on_known_rankings():
    assert rank_biased_overlap([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert rank_biased_overlap([1, 2, 3], [4, 5, 6]) == pytest.approx(0.0)
    head = rank_biased_overlap([1, 2, 3, 4], [1, 2, 4, 3])
    tail = rank_biased_overlap([1, 2, 3, 4], [2, 1, 3, 4])
    assert 0.0 < tail < head < 1.0


def test_robustness_requires_known_or_declared_partitions(explainer_factory, data):
    X, _ = data
    explainer = explainer_factory(max_iterations=3)
    shared = [explainer.explain(x, segmentation=Segmentation(_strips())) for x in X[:4]]
    mixed = [explainer.explain(x, segmentation=Segmentation(_strips(k % 2 == 0))) for k, x in enumerate(X[:4])]
    assert 0.0 <= robustness_score(shared, X[:4]) <= 1.0
    with pytest.raises(ValueError, match="different partitions"):
        robustness_score(mixed, X[:4])
    orders = [e.order for e in shared]
    with pytest.raises(ValueError, match="partitions behind the rankings are unknown"):
        robustness_score(orders, X[:4])
    declared = robustness_score(orders, X[:4], shared_partition=True)
    assert declared == pytest.approx(robustness_score(shared, X[:4]))
    with pytest.raises(ValueError, match="Leave it out"):
        robustness_score(shared, X[:4], shared_partition=True)


def test_baselines_align_with_the_protocol(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="lowneg")
    seg = explainer.segment(high_image)
    objective, _ = explainer.build_objective(high_image, segmentation=seg)
    np.testing.assert_allclose(feature_occlusion(explainer, high_image, seg), objective.single_segment_drops())
    scores = segment_scores(high_image[..., 0], seg)
    assert len(scores) == seg.n_segments
    assert ranking_from_scores([0.1, 0.9, 0.5]) == [1, 2, 0]
    table = compare_rankings(explainer, high_image, {"identity": list(range(seg.n_segments))})
    assert list(table["method"]) == ["identity"]


def test_rankings_study_scores_sofi_under_its_own_seed(explainer_factory, high_image):
    explainer = explainer_factory(marginalization="lowneg", random_state=None)
    study = Experiment(explainer)
    frame = study.rankings(high_image, plot=False)
    sofi = study.explanations_["SOFI"]
    found = explainer.explain(high_image, segmentation=sofi.segmentation, random_state=sofi.random_state)
    assert found.order == sofi.order and found.ds_raw == pytest.approx(sofi.ds_raw)
    assert {"SOFI", "Occlusion", "Random"} <= set(frame["setting"])


def test_operator_study_lists_inadmissible_operators(explainer_factory, high_image):
    study = Experiment(explainer_factory(), random_state=0)
    roi = np.zeros((SIZE, SIZE), bool)
    roi[:, : SIZE // 2] = True
    flat = np.full_like(high_image, 0.75)
    frame = study.operators(flat, ["segment_mean", "lowneg"], plot=False, mask=roi)
    status = dict(zip(frame["setting"], frame["status"]))
    assert status["lowneg"] == "ok"
    assert status["segment_mean"].startswith("inadmissible")
    assert list(frame["setting"]) == ["segment_mean", "lowneg"]
    assert all(roi[s.rows, s.cols].all() for s in study.explanations_["lowneg"].segments)


def test_studies_and_batch_run(explainer_factory, data, high_image):
    X, y = data
    study = Experiment(explainer_factory(max_iterations=5), random_state=0)
    assert len(study.batch(X[:2], y[:2])) == 2
    assert len(study.segment_counts(high_image, [6, 12], plot=False)) == 2
    assert len(study.compactness(high_image, [0.1, 1.0], plot=False)) == 2
    assert len(study.reliable_instances(X, y)) == len(X)


def test_every_figure_draws(explanation, tmp_path):
    explanation.plot_explanation()
    explanation.plot_segmentation()
    explanation.plot_marginalization()
    explanation.plot_overlay()
    explanation.plot_importance_map()
    from sofiimg.animation import animate_marginalization

    paths = animate_marginalization(explanation, filename=str(tmp_path / "file"))
    assert paths == [str(tmp_path / "file.gif")] and (tmp_path / "file.gif").exists()


def test_plot_animation_in_and_outside_a_notebook(explanation, tmp_path):
    import importlib.util

    if importlib.util.find_spec("IPython") is None:
        with pytest.raises(ImportError, match="needs IPython"):
            explanation.plot_animation(filename=str(tmp_path / "run"))
        return
    image = explanation.plot_animation(filename=str(tmp_path / "run"))
    assert image is not None and (tmp_path / "run.gif").exists()
    with pytest.raises(ValueError, match="must include 'gif'"):
        explanation.plot_animation(filename=str(tmp_path / "video"), formats=("mp4",))


def test_images_without_a_faithful_rendering_are_refused(explanation):
    from sofiimg.plotting import plot_segmentation

    four = np.zeros((SIZE, SIZE, 4))
    with pytest.raises(ValueError, match="cannot be drawn directly"):
        plot_segmentation(four, explanation.segmentation)
