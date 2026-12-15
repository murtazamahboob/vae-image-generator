"""Synthetic 16x16 pattern data, generated entirely in code.

Six fictional pattern families (bars, cross, ring, square, diagonal,
checker block) are drawn with seeded jitter — position, thickness,
intensity, and light pixel noise — so a fresh clone needs no dataset
download and every run sees identical data. Pixel values lie in [0, 1].
Nothing here is a real image; the patterns only exist to give the VAE a
structured, learnable distribution with known variety.
"""

from __future__ import annotations

import numpy as np

IMAGE_SIZE = 16
PATTERN_NAMES = ("hbar", "vbar", "cross", "ring", "square", "diag")


def _blank() -> np.ndarray:
    return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)


def _draw(pattern: str, rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    intensity = float(rng.uniform(0.75, 1.0))
    thick = int(rng.integers(1, 4))  # 1..3 px
    if pattern == "hbar":
        row = int(rng.integers(2, IMAGE_SIZE - 2))
        c0 = int(rng.integers(1, 4))
        c1 = int(rng.integers(IMAGE_SIZE - 4, IMAGE_SIZE))
        img[row : row + thick, c0:c1] = intensity
    elif pattern == "vbar":
        col = int(rng.integers(2, IMAGE_SIZE - 2))
        r0 = int(rng.integers(1, 4))
        r1 = int(rng.integers(IMAGE_SIZE - 4, IMAGE_SIZE))
        img[r0:r1, col : col + thick] = intensity
    elif pattern == "cross":
        row = int(rng.integers(4, IMAGE_SIZE - 4))
        col = int(rng.integers(4, IMAGE_SIZE - 4))
        img[row : row + thick, 1:-1] = intensity
        img[1:-1, col : col + thick] = intensity
    elif pattern == "ring":
        cy = float(rng.uniform(6.5, 9.5))
        cx = float(rng.uniform(6.5, 9.5))
        radius = float(rng.uniform(3.5, 5.5))
        yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        img[np.abs(dist - radius) < 0.9] = intensity
    elif pattern == "square":
        size = int(rng.integers(4, 8))
        r0 = int(rng.integers(1, IMAGE_SIZE - size))
        c0 = int(rng.integers(1, IMAGE_SIZE - size))
        img[r0 : r0 + size, c0 : c0 + size] = intensity
    elif pattern == "diag":
        offset = int(rng.integers(-3, 4))
        for i in range(IMAGE_SIZE):
            j = i + offset
            for t in range(thick):
                if 0 <= j + t < IMAGE_SIZE:
                    img[i, j + t] = intensity
    else:  # pragma: no cover - guarded by PATTERN_NAMES
        raise ValueError(f"unknown pattern: {pattern}")
    # Light seeded pixel noise keeps the task from being trivially clean.
    img += rng.normal(0.0, 0.03, size=img.shape)
    return np.clip(img, 0.0, 1.0)


def make_dataset(
    n_train: int = 960, n_test: int = 240, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_test, y_test), flattened float64 in [0, 1].

    Patterns cycle evenly through the six families, then a seeded shuffle
    splits train/test, so class balance is exact and reproducible.
    """
    rng = np.random.default_rng(seed)
    total = n_train + n_test
    images = np.empty((total, IMAGE_SIZE * IMAGE_SIZE), dtype=np.float64)
    labels = np.empty(total, dtype=np.int64)
    for i in range(total):
        cls = i % len(PATTERN_NAMES)
        images[i] = _draw(PATTERN_NAMES[cls], rng).reshape(-1)
        labels[i] = cls
    order = rng.permutation(total)
    images, labels = images[order], labels[order]
    return images[:n_train], labels[:n_train], images[n_train:], labels[n_train:]


def mean_image_mse(x_train: np.ndarray, x_test: np.ndarray) -> float:
    """MSE of predicting every test image with the train mean image."""
    mean = x_train.mean(axis=0, keepdims=True)
    return float(np.mean((x_test - mean) ** 2))
