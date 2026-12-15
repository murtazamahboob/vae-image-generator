"""Seeded ground-truth benchmark for the VAE.

Every gate checks a property that must hold if the implementation is
correct — ELBO improves with training, reconstruction beats the
mean-image baseline, interpolation endpoints are exact, the latent path
is smooth, prior samples are diverse (no mode collapse to one image),
and training is deterministic. The PCA comparison is reported honestly
with no gate: on simple synthetic shapes a linear model can be strong,
and the point is to show the numbers, not to win by assertion.
"""

from __future__ import annotations

import numpy as np

from .data import make_dataset, mean_image_mse
from .model import VAE
from .pca import PCABaseline
from .render import interpolate

SEED = 42
EPOCHS = 50


def train_default(seed: int = SEED, epochs: int = EPOCHS):
    """Train the standard model; returns (model, history, splits)."""
    x_train, _, x_test, _ = make_dataset(seed=seed)
    model = VAE(seed=seed)
    history = model.fit(x_train, epochs=epochs)
    return model, history, x_train, x_test


def run_benchmark(seed: int = SEED, epochs: int = EPOCHS) -> dict:
    model, history, x_train, x_test = train_default(seed=seed, epochs=epochs)

    recon = model.reconstruct(x_test)
    vae_mse = float(np.mean((x_test - recon) ** 2))
    mean_mse = mean_image_mse(x_train, x_test)
    pca = PCABaseline(n_components=model.latent_dim).fit(x_train)
    pca_mse = pca.mse(x_test)

    # Interpolation: endpoints must equal the two reconstructions exactly,
    # and consecutive steps must be smaller than the full endpoint jump.
    path = interpolate(model, x_test[0], x_test[1], steps=8)
    endpoints_exact = bool(
        np.allclose(path[0], model.reconstruct(x_test[0:1])[0])
        and np.allclose(path[-1], model.reconstruct(x_test[1:2])[0])
    )
    steps = [float(np.linalg.norm(path[i + 1] - path[i])) for i in range(len(path) - 1)]
    endpoint_dist = float(np.linalg.norm(path[-1] - path[0]))
    smooth = bool(endpoint_dist > 0 and max(steps) < endpoint_dist)

    # Prior samples must vary (guards against collapse to a single image).
    rng = np.random.default_rng(seed + 7)
    samples = model.sample(16, rng)
    sample_std = float(np.mean(np.std(samples, axis=0)))

    # Determinism: same seed, short retrain -> identical weights.
    tiny_a = VAE(seed=seed)
    tiny_b = VAE(seed=seed)
    tiny_a.fit(x_train[:128], epochs=3)
    tiny_b.fit(x_train[:128], epochs=3)
    deterministic = all(
        np.array_equal(tiny_a.params[k], tiny_b.params[k]) for k in tiny_a.params
    )

    gates = {
        "elbo_improves": bool(history[-1] < history[0]),
        "beats_mean_baseline": bool(vae_mse < mean_mse),
        "interpolation_endpoints_exact": endpoints_exact,
        "interpolation_smooth": smooth,
        "samples_diverse": bool(sample_std > 0.03),
        "training_deterministic": bool(deterministic),
    }
    return {
        "loss_first_epoch": history[0],
        "loss_last_epoch": history[-1],
        "vae_test_mse": vae_mse,
        "mean_image_mse": mean_mse,
        "pca_test_mse": pca_mse,
        "sample_std": sample_std,
        "gates": gates,
        "all_pass": all(gates.values()),
    }
