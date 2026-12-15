"""Variational autoencoder from scratch in pure NumPy.

Architecture (single hidden layer each side, tanh hidden units):

    encoder: x (D) -> tanh -> mu (L), logvar (L)
    sample:  z = mu + exp(0.5 * logvar) * eps,  eps ~ N(0, I)   (reparameterization)
    decoder: z (L) -> tanh -> sigmoid logits (D)

Loss per sample (negative ELBO, summed over pixels / latent dims):

    BCE(reconstruction, x) + KL( N(mu, sigma^2) || N(0, I) )

Training is minibatch Adam implemented from scratch. Everything is seeded
through one ``numpy.random.Generator`` stream, so two runs with the same
seed produce bit-identical weights. Weights save/load as plain JSON.
"""

from __future__ import annotations

import json
import math

import numpy as np


def _sigmoid(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30.0, 30.0)))


class Adam:
    """Adam optimizer over a dict of parameter arrays."""

    def __init__(self, params: dict[str, np.ndarray], lr: float = 0.003,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for k in params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class VAE:
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128,
                 latent_dim: int = 8, seed: int = 42):
        self.input_dim, self.hidden_dim, self.latent_dim = input_dim, hidden_dim, latent_dim
        rng = np.random.default_rng(seed)

        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            return rng.normal(0.0, scale, size=(fan_in, fan_out))

        self.params: dict[str, np.ndarray] = {
            "W1": xavier(input_dim, hidden_dim), "b1": np.zeros(hidden_dim),
            "Wmu": xavier(hidden_dim, latent_dim), "bmu": np.zeros(latent_dim),
            "Wlv": xavier(hidden_dim, latent_dim), "blv": np.zeros(latent_dim),
            "W2": xavier(latent_dim, hidden_dim), "b2": np.zeros(hidden_dim),
            "W3": xavier(hidden_dim, input_dim), "b3": np.zeros(input_dim),
        }
        self._rng = rng

    # -- forward pieces -------------------------------------------------
    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        h = np.tanh(x @ p["W1"] + p["b1"])
        return h @ p["Wmu"] + p["bmu"], h @ p["Wlv"] + p["blv"]

    def decode(self, z: np.ndarray) -> np.ndarray:
        p = self.params
        h = np.tanh(z @ p["W2"] + p["b2"])
        return _sigmoid(h @ p["W3"] + p["b3"])

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """Deterministic reconstruction through the posterior mean (eps = 0)."""
        mu, _ = self.encode(x)
        return self.decode(mu)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n images from the prior N(0, I) through the decoder."""
        z = rng.normal(0.0, 1.0, size=(n, self.latent_dim))
        return self.decode(z)

    # -- loss + gradients ----------------------------------------------
    def loss_and_grads(self, x: np.ndarray, eps: np.ndarray):
        """Mean negative-ELBO loss over the batch and exact gradients.

        ``eps`` is passed in (not sampled) so gradient checks can hold the
        noise fixed and compare against finite differences.
        """
        p = self.params
        n = x.shape[0]
        # Forward.
        h1 = np.tanh(x @ p["W1"] + p["b1"])
        mu = h1 @ p["Wmu"] + p["bmu"]
        logvar = h1 @ p["Wlv"] + p["blv"]
        std = np.exp(0.5 * logvar)
        z = mu + std * eps
        h2 = np.tanh(z @ p["W2"] + p["b2"])
        logits = h2 @ p["W3"] + p["b3"]
        recon = _sigmoid(logits)
        # Loss: BCE summed over pixels + KL summed over latent dims.
        recon_c = np.clip(recon, 1e-9, 1 - 1e-9)
        bce = -np.sum(x * np.log(recon_c) + (1 - x) * np.log(1 - recon_c), axis=1)
        kl = -0.5 * np.sum(1 + logvar - mu ** 2 - np.exp(logvar), axis=1)
        loss = float(np.mean(bce + kl))
        # Backward. d(BCE)/d(logits) = recon - x.
        dlogits = (recon - x) / n
        grads: dict[str, np.ndarray] = {}
        grads["W3"] = h2.T @ dlogits
        grads["b3"] = dlogits.sum(axis=0)
        dh2 = (dlogits @ p["W3"].T) * (1 - h2 ** 2)
        grads["W2"] = z.T @ dh2
        grads["b2"] = dh2.sum(axis=0)
        dz = dh2 @ p["W2"].T
        dmu = dz + mu / n
        dlogvar = dz * (0.5 * std * eps) + 0.5 * (np.exp(logvar) - 1) / n
        grads["Wmu"] = h1.T @ dmu
        grads["bmu"] = dmu.sum(axis=0)
        grads["Wlv"] = h1.T @ dlogvar
        grads["blv"] = dlogvar.sum(axis=0)
        dh1 = (dmu @ p["Wmu"].T + dlogvar @ p["Wlv"].T) * (1 - h1 ** 2)
        grads["W1"] = x.T @ dh1
        grads["b1"] = dh1.sum(axis=0)
        return loss, grads, float(np.mean(bce)), float(np.mean(kl))

    def evaluate_loss(self, x: np.ndarray, seed: int = 123) -> float:
        """Negative ELBO on data with fixed evaluation noise."""
        rng = np.random.default_rng(seed)
        eps = rng.normal(0.0, 1.0, size=(x.shape[0], self.latent_dim))
        loss, _, _, _ = self.loss_and_grads(x, eps)
        return loss

    # -- training --------------------------------------------------------
    def fit(self, x: np.ndarray, epochs: int = 50, batch_size: int = 64,
            lr: float = 0.003) -> list[float]:
        """Train with minibatch Adam; returns the per-epoch mean loss."""
        opt = Adam(self.params, lr=lr)
        history: list[float] = []
        n = x.shape[0]
        for _ in range(epochs):
            order = self._rng.permutation(n)
            epoch_losses = []
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                batch = x[idx]
                eps = self._rng.normal(0.0, 1.0, size=(batch.shape[0], self.latent_dim))
                loss, grads, _, _ = self.loss_and_grads(batch, eps)
                opt.step(self.params, grads)
                epoch_losses.append(loss)
            history.append(float(np.mean(epoch_losses)))
        return history

    # -- persistence -----------------------------------------------------
    def save_json(self, path: str) -> None:
        payload = {
            "input_dim": self.input_dim, "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "params": {k: v.tolist() for k, v in self.params.items()},
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    @classmethod
    def load_json(cls, path: str) -> "VAE":
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        model = cls(payload["input_dim"], payload["hidden_dim"], payload["latent_dim"])
        model.params = {k: np.asarray(v, dtype=np.float64)
                        for k, v in payload["params"].items()}
        return model
