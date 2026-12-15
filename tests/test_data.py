"""Data tests: shape, range, balance, determinism."""

import numpy as np

from vaegen.data import IMAGE_SIZE, PATTERN_NAMES, make_dataset, mean_image_mse


def test_dataset_shapes_and_range():
    x_train, y_train, x_test, y_test = make_dataset()
    assert x_train.shape == (960, IMAGE_SIZE * IMAGE_SIZE)
    assert x_test.shape == (240, IMAGE_SIZE * IMAGE_SIZE)
    assert y_train.shape == (960,) and y_test.shape == (240,)
    assert float(x_train.min()) >= 0.0 and float(x_train.max()) <= 1.0
    assert set(np.unique(y_train)) == set(range(len(PATTERN_NAMES)))


def test_dataset_is_deterministic():
    a = make_dataset(seed=42)
    b = make_dataset(seed=42)
    for left, right in zip(a, b):
        assert np.array_equal(left, right)


def test_dataset_seed_changes_data():
    a = make_dataset(seed=42)[0]
    b = make_dataset(seed=7)[0]
    assert not np.array_equal(a, b)


def test_classes_are_balanced_overall():
    _, y_train, _, y_test = make_dataset()
    counts = np.bincount(np.concatenate([y_train, y_test]), minlength=6)
    assert np.all(counts == 200)  # 1200 images / 6 families


def test_mean_image_mse_positive_and_finite():
    x_train, _, x_test, _ = make_dataset()
    value = mean_image_mse(x_train, x_test)
    assert np.isfinite(value) and value > 0.0


def test_patterns_are_not_blank():
    x_train, _, _, _ = make_dataset()
    # Every generated image carries a drawn shape, not just noise.
    assert float(np.min(x_train.max(axis=1))) > 0.5
