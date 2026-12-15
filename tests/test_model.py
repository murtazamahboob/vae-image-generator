"""Model tests: gradient check, learning, determinism, persistence."""

import numpy as np
import pytest

from vaegen.data import make_dataset, mean_image_mse
from vaegen.model import VAE


def _tiny_model_and_batch():
    rng = np.random.default_rng(0)
    model = VAE(input_dim=16, hidden_dim=8, latent_dim=3, seed=3)
    x = rng.uniform(0.0, 1.0, size=(5, 16))
    eps = rng.normal(0.0, 1.0, size=(5, 3))
    return model, x, eps


def test_gradient_check_tiny_network():
    """Analytic gradients match finite differences with eps held fixed."""
    model, x, eps = _tiny_model_and_batch()
    _, grads, _, _ = model.loss_and_grads(x, eps)
    rng = np.random.default_rng(1)
    checked = 0
    for key in ["W1", "Wmu", "Wlv", "W2", "W3", "bmu"]:
        param = model.params[key]
        for _ in range(4):
            idx = tuple(int(rng.integers(0, s)) for s in param.shape)
            original = param[idx]
            h = 1e-5
            param[idx] = original + h
            plus, _, _, _ = model.loss_and_grads(x, eps)
            param[idx] = original - h
            minus, _, _, _ = model.loss_and_grads(x, eps)
            param[idx] = original
            numeric = (plus - minus) / (2 * h)
            analytic = grads[key][idx]
            assert abs(numeric - analytic) < 1e-4 + 1e-3 * abs(numeric), (
                f"{key}{idx}: numeric {numeric} vs analytic {analytic}"
            )
            checked += 1
    assert checked == 24


def test_loss_decreases_with_training():
    x_train, _, _, _ = make_dataset()
    model = VAE(seed=42)
    history = model.fit(x_train, epochs=8)
    assert history[-1] < history[0]


def test_reconstruction_beats_mean_baseline():
    x_train, _, x_test, _ = make_dataset()
    model = VAE(seed=42)
    model.fit(x_train, epochs=20)
    vae_mse = float(np.mean((x_test - model.reconstruct(x_test)) ** 2))
    assert vae_mse < mean_image_mse(x_train, x_test)


def test_training_is_deterministic():
    x_train, _, _, _ = make_dataset()
    a, b = VAE(seed=42), VAE(seed=42)
    a.fit(x_train[:128], epochs=3)
    b.fit(x_train[:128], epochs=3)
    for key in a.params:
        assert np.array_equal(a.params[key], b.params[key])


def test_encode_decode_shapes_and_range():
    model = VAE(seed=42)
    x = np.zeros((4, 256))
    mu, logvar = model.encode(x)
    assert mu.shape == (4, 8) and logvar.shape == (4, 8)
    out = model.decode(mu)
    assert out.shape == (4, 256)
    assert float(out.min()) > 0.0 and float(out.max()) < 1.0  # sigmoid range


def test_sample_shape_and_range():
    model = VAE(seed=42)
    samples = model.sample(5, np.random.default_rng(0))
    assert samples.shape == (5, 256)
    assert float(samples.min()) >= 0.0 and float(samples.max()) <= 1.0


def test_save_load_round_trip(tmp_path):
    model = VAE(seed=42)
    path = str(tmp_path / "weights.json")
    model.save_json(path)
    loaded = VAE.load_json(path)
    x = np.random.default_rng(0).uniform(0, 1, size=(3, 256))
    assert np.allclose(model.reconstruct(x), loaded.reconstruct(x))


def test_kl_is_zero_at_prior():
    """mu=0, logvar=0 must give KL=0 (checked via loss decomposition)."""
    model = VAE(input_dim=16, hidden_dim=8, latent_dim=3, seed=3)
    for key in ("Wmu", "bmu", "Wlv", "blv"):
        model.params[key][...] = 0.0
    x = np.full((2, 16), 0.5)
    eps = np.zeros((2, 3))
    _, _, _, kl = model.loss_and_grads(x, eps)
    assert kl == pytest.approx(0.0, abs=1e-9)
