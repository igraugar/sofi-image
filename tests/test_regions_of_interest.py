"""How the explainer reads a region of interest and the segmentation arguments."""

import numpy as np
import pytest

from conftest import SIZE
from sofiimg.segmentation import Segmentation, slic_segmentation


def _strips(vertical=True, n=4):
    labels = np.repeat(np.arange(n), SIZE // n)
    return labels[None, :].repeat(SIZE, 0) if vertical else labels[:, None].repeat(SIZE, 1)


def _left_roi():
    roi = np.zeros((SIZE, SIZE), bool)
    roi[:, : SIZE // 2] = True
    return roi


def test_binary_masks_in_every_common_storage_are_accepted(explainer_factory, high_image):
    explainer = explainer_factory()
    roi = _left_roi()
    reference = explainer.segment(high_image, mask=roi).mask
    for stored in (roi.astype(np.uint8), roi.astype(np.uint8) * 255, roi.astype(float), np.repeat(roi[..., None], 3, -1)):
        np.testing.assert_array_equal(explainer.segment(high_image, mask=stored).mask, reference)


def test_soft_or_inconsistent_masks_are_refused(explainer_factory, high_image):
    explainer = explainer_factory()
    soft = np.linspace(0, 1, SIZE * SIZE).reshape(SIZE, SIZE)
    with pytest.raises(ValueError, match="must be binary"):
        explainer.segment(high_image, mask=soft)
    disagree = np.zeros((SIZE, SIZE, 2), bool)
    disagree[..., 0] = _left_roi()
    with pytest.raises(ValueError, match="channels that disagree"):
        explainer.segment(high_image, mask=disagree)
    with pytest.raises(ValueError, match="covers"):
        explainer.segment(high_image, mask=np.ones((8, 8), bool))
    with pytest.raises(ValueError, match="empty"):
        explainer.segment(high_image, mask=np.zeros((SIZE, SIZE), bool))


def test_region_confines_slic_and_every_public_entry_point(explainer_factory, high_image):
    explainer = explainer_factory()
    roi = _left_roi()

    def confined(segments):
        return all(roi[s.rows, s.cols].all() for s in segments)

    assert confined(explainer.segment(high_image, mask=roi))
    assert confined(explainer.explain(high_image, mask=roi).segments)
    objective, _ = explainer.build_objective(high_image, mask=roi)
    assert confined(objective.segmentation)
    n = explainer.segment(high_image, mask=roi).n_segments
    assert confined(explainer.score_ranking(high_image, list(range(n)), mask=roi).segments)
    facts = explainer.inspect(high_image, mask=roi, plot=False, printout=False)
    assert facts


def test_region_confines_a_ready_segmentation(explainer_factory, high_image):
    explainer = explainer_factory()
    roi = _left_roi()
    ready = slic_segmentation(high_image, n_segments=12, compactness=0.2)
    explanation = explainer.explain(high_image, segmentation=ready, mask=roi)
    assert all(roi[s.rows, s.cols].all() for s in explanation.segments)
    total = sum(s.area for s in explanation.segments)
    assert total == roi.sum()


def test_label_map_keeps_its_segments_and_accepts_a_region(explainer_factory, high_image, data, model):
    from sofiimg import SOFIExplainer

    X, y = data
    labels = _strips()
    explainer = SOFIExplainer(model, X, y, classes=["low", "high"], segmentation="mask",
                              segmentation_params={"mask": labels}, verbose=False)
    assert explainer.segment(high_image).n_segments == 4
    confined = explainer.segment(high_image, mask=_left_roi())
    assert confined.n_segments == 2
    per_call = explainer_factory().segment(high_image, segmentation="mask", mask=labels)
    assert per_call.n_segments == 4


def test_conflicting_or_inapplicable_settings_are_refused(data, model):
    from sofiimg import SOFIExplainer

    X, y = data
    roi = _left_roi()
    with pytest.raises(ValueError, match="Give it once"):
        SOFIExplainer(model, X, y, segmentation_params={"mask": roi}, mask=roi, verbose=False)
    with pytest.raises(ValueError, match="name different procedures"):
        SOFIExplainer(model, X, y, segmentation="mask", segmentation_params={"method": "slic"}, verbose=False)
    with pytest.raises(ValueError, match="does not take"):
        SOFIExplainer(model, X, y, segmentation_params={"n_segment": 10}, verbose=False)
    with pytest.raises(ValueError, match="would ignore them"):
        SOFIExplainer(model, X, y, segmentation="mask",
                      segmentation_params={"mask": _strips(), "n_segments": 4}, verbose=False)


def test_per_call_arguments_must_fit_the_per_call_procedure(explainer_factory, high_image):
    explainer = explainer_factory()
    with pytest.raises(ValueError, match="would ignore them"):
        explainer.segment(high_image, segmentation=Segmentation(_strips()), n_segments=5)
    with pytest.raises(ValueError, match="not both"):
        explainer.segment(high_image, segmentation="slic", method="slic")
    # the constructor configures SLIC, and a per-call label map is unaffected by it
    assert explainer.segment(high_image, segmentation="mask", mask=_strips()).n_segments == 4
    assert explainer.segment(high_image, n_segments=6).n_segments != explainer.segment(high_image).n_segments


def test_region_confines_a_ready_segmentation_on_every_route(explainer_factory, high_image):
    from sofiimg import Experiment

    explainer = explainer_factory()
    roi = _left_roi()
    ready = slic_segmentation(high_image, n_segments=12, compactness=0.2)

    def confined(segments):
        return all(roi[s.rows, s.cols].all() for s in segments)

    assert confined(explainer.segment(high_image, segmentation=ready, mask=roi))
    objective, _ = explainer.build_objective(high_image, segmentation=ready, mask=roi)
    assert confined(objective.segmentation)
    n = objective.n_segments
    assert confined(explainer.score_ranking(high_image, list(range(n)), segmentation=ready, mask=roi).segments)
    study = Experiment(explainer, random_state=0)
    study.rankings(high_image, segmentation=ready, mask=roi, plot=False)
    assert all(confined(e.segments) for e in study.explanations_.values())
    study.operators(high_image, ["lowneg"], segmentation=ready, mask=roi, plot=False)
    assert confined(study.explanations_["lowneg"].segments)
