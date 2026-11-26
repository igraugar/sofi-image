"""Partitions, regions of interest and the arguments that configure them."""

import numpy as np
import pytest

from sofiimg.segmentation import Segmentation, build_segmentation, segmentation_from_mask, slic_segmentation


def _roi(size=64):
    roi = np.zeros((size, size), bool)
    roi[10:54, 8:28] = True
    roi[10:54, 36:56] = True
    return roi


@pytest.mark.parametrize("n_segments", [3, 12, 40])
@pytest.mark.parametrize("island", [False, True])
def test_masked_slic_covers_exactly_the_region(n_segments, island):
    image = np.random.default_rng(n_segments).random((64, 64))
    roi = _roi()
    if island:
        roi[2:5, 59:62] = True
    seg = slic_segmentation(image, n_segments=n_segments, compactness=0.2, mask=roi)
    assert (seg.mask[roi] >= 0).all(), "a pixel of the region was left out"
    assert (seg.mask[~roi] == -1).all(), "a pixel outside the region was segmented"
    assert sorted(np.unique(seg.mask[roi])) == list(range(seg.n_segments))


def test_unmasked_slic_covers_the_whole_image():
    seg = slic_segmentation(np.random.default_rng(0).random((48, 48)), n_segments=16, compactness=0.2)
    assert (seg.mask >= 0).all()
    assert sum(s.area for s in seg) == 48 * 48


def test_masked_slic_refuses_bad_masks():
    image = np.zeros((32, 32))
    with pytest.raises(ValueError, match="boolean array"):
        slic_segmentation(image, mask=np.ones((32, 32)))
    with pytest.raises(ValueError, match="boolean array"):
        slic_segmentation(image, mask=np.ones((16, 16), bool))
    with pytest.raises(ValueError, match="empty"):
        slic_segmentation(image, mask=np.zeros((32, 32), bool))


def test_convert2lab_on_grayscale_is_refused():
    with pytest.raises(ValueError, match="convert2lab"):
        slic_segmentation(np.zeros((32, 32)), convert2lab=True)


def test_unknown_or_inapplicable_arguments_are_refused():
    image = np.zeros((16, 16, 1))
    with pytest.raises(ValueError, match="does not take"):
        build_segmentation(image, "slic", n_segment=10)
    labels = np.repeat(np.arange(4), 4)[None, :].repeat(16, 0)
    with pytest.raises(ValueError, match="label map alone"):
        build_segmentation(image, "mask", mask=labels, n_segments=4)
    with pytest.raises(ValueError, match="no procedure arguments"):
        build_segmentation(image, Segmentation(labels), n_segments=4)
    with pytest.raises(ValueError, match="Unknown segmentation"):
        build_segmentation(image, "quickshift")


def test_label_maps_must_hold_integers_and_match_the_image():
    with pytest.raises(ValueError, match="whole numbers"):
        Segmentation(np.full((8, 8), 0.5))
    with pytest.raises(ValueError, match="not a label map"):
        Segmentation(np.ones((8, 8), bool))
    whole = Segmentation(np.full((8, 8), 2.0))
    assert whole.n_segments == 1
    with pytest.raises(ValueError, match="must be shaped"):
        build_segmentation(np.zeros((8, 8, 1)), "mask", mask=np.zeros((4, 4), int))
    with pytest.raises(ValueError, match="must be shaped"):
        build_segmentation(np.zeros((8, 8, 1)), np.zeros((8, 8, 2), int))


def test_label_map_is_renumbered_and_negative_values_stay_out():
    labels = np.array([[5, 5, -1], [9, 9, -1], [5, 9, -3]])
    seg = Segmentation(labels)
    assert seg.n_segments == 2
    assert (seg.mask[labels < 0] == -1).all()
    assert set(np.unique(seg.mask[labels >= 0])) == {0, 1}


def test_boolean_mask_becomes_one_segment():
    roi = np.zeros((8, 8), bool)
    roi[2:6, 2:6] = True
    seg = segmentation_from_mask(roi)
    assert seg.n_segments == 1 and seg[0].area == 16


def test_segments_carry_consistent_geometry():
    labels = np.repeat(np.arange(4), 4)[None, :].repeat(16, 0)
    seg = Segmentation(labels)
    for segment in seg:
        rows, cols = segment.rows, segment.cols
        assert segment.area == len(rows) == 64
        r0, r1, c0, c1 = segment.bbox
        assert rows.min() == r0 and rows.max() + 1 == r1
        assert cols.min() == c0 and cols.max() + 1 == c1
