"""Loading images and masks, bundled or local."""

import numpy as np
import pytest
from PIL import Image

from sofiimg import load_dataset, load_image_folder
from sofiimg.data import bundled_path


def _write_tree(root, classes=("cat", "dog"), n=3, size=8, masks=True, broken_mask=None):
    for split in ("train", "test"):
        for name in classes:
            folder = root / "images" / split / name
            folder.mkdir(parents=True)
            for k in range(n):
                Image.fromarray(np.full((size, size), 40 * k, np.uint8)).save(folder / f"{k}.png")
                if masks and not (broken_mask == (split, name, k)):
                    target = root / "masks" / split / name
                    target.mkdir(parents=True, exist_ok=True)
                    mask = np.zeros((size, size), np.uint8)
                    mask[2:6, 2:6] = 255
                    Image.fromarray(mask).save(target / f"{k}.png")


def test_bundled_dataset_loads_every_mask():
    if bundled_path() is None or not (bundled_path() / "pneumonia").is_dir():
        pytest.skip("the bundled images are not installed")
    data = load_dataset("pneumonia")
    assert data.has_masks
    assert data.masks_train.shape[0] == len(data.X_train) == 2532
    assert data.masks_test.shape[0] == len(data.X_test) == 634
    assert data.masks_train.dtype == bool and data.masks_train.any(axis=(1, 2)).all()
    assert data.classes == ["NORMAL", "PNEUMONIA"]


def test_local_tree_with_masks_and_caller_order(tmp_path):
    _write_tree(tmp_path)
    data = load_image_folder(tmp_path / "images", classes=["dog", "cat"], mask_directory=tmp_path / "masks")
    assert data.classes == ["dog", "cat"]
    assert list(data.y_train[:3]) == ["dog"] * 3
    np.testing.assert_array_equal(data.codes(["cat", "dog"]), [1, 0])
    assert data.masks_train.sum(axis=(1, 2)).tolist() == [16] * 6


def test_incomplete_mask_tree_is_an_error(tmp_path):
    _write_tree(tmp_path, broken_mask=("train", "dog", 1))
    with pytest.raises(FileNotFoundError, match="No mask was found"):
        load_image_folder(tmp_path / "images", mask_directory=tmp_path / "masks")


def test_non_binary_mask_is_an_error(tmp_path):
    _write_tree(tmp_path)
    Image.fromarray(np.full((8, 8), 128, np.uint8)).save(tmp_path / "masks" / "train" / "cat" / "0.png")
    with pytest.raises(ValueError, match="not binary"):
        load_image_folder(tmp_path / "images", mask_directory=tmp_path / "masks")


def test_repeated_classes_are_an_error(tmp_path):
    _write_tree(tmp_path, masks=False)
    with pytest.raises(ValueError, match="repeat"):
        load_image_folder(tmp_path / "images", classes=["cat", "cat"])
