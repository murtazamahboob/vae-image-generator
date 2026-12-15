"""PCA baseline from scratch (via NumPy SVD) for honest comparison.

The VAE compresses each image into ``latent_dim`` numbers non-linearly;
PCA does the same linearly with ``k`` components. Reporting both test
reconstruction errors — with no claim that one must beat the other — is
the honest way to show what the non-linear latent space buys.
"""

from __future__ import annotations

import numpy as np


class PCABaseline:
    def __init__(self, n_components: int = 8):
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # (k, D)

    def fit(self, x: np.ndarray) -> "PCABaseline":
        self.mean_ = x.mean(axis=0, keepdims=True)
        centered = x - self.mean_
        # Economy SVD: rows of Vt are the principal directions.
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[: self.n_components]
        return self

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        centered = x - self.mean_
        coeffs = centered @ self.components_.T
        return self.mean_ + coeffs @ self.components_

    def mse(self, x: np.ndarray) -> float:
        return float(np.mean((x - self.reconstruct(x)) ** 2))
