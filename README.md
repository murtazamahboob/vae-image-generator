# VAE Image Generator — Variational Autoencoder from Scratch

A variational autoencoder (VAE) image generator built from scratch in
pure NumPy (no PyTorch, no TensorFlow, no API key, fully offline): an MLP
encoder learns a distribution over an 8-dimensional latent space, the
reparameterization trick makes sampling differentiable, and an MLP decoder
turns latent vectors back into 16×16 images. It trains on synthetic
patterns generated entirely in code — no dataset download — and ships
with latent-space tools (prior sampling, interpolation, per-dimension
traversal), a PCA baseline for honest comparison, and a seeded
correctness benchmark.

Every image in this project is **synthetic and generated in code** from a
fixed seed (bars, crosses, rings, squares, diagonals with jitter). The
demo proves the ELBO training, gradients, and latent geometry are correct
on structured toy data — that is a statement about the code, not about
real-world image generation quality.

## Why this project is different

- **Gradients you can check.** Backpropagation through the
  reparameterization trick is written by hand, and the test suite verifies
  it against finite differences on a tiny network (24 parameters across
  all layers, noise held fixed). A second test pins the KL term to exactly
  zero at the prior.
- **An honest baseline, reported either way.** Test reconstruction MSE is
  printed next to a mean-image baseline and a same-width PCA baseline
  (8 components, fit by SVD from scratch). On the bundled patterns the VAE
  scores 0.02166 vs mean 0.07955 and PCA-8 0.04248 — but the benchmark
  gates only on beating the mean; the PCA number is shown, never hidden.
- **Latent space as a first-class output.** Prior samples, straight-line
  interpolations between two images' posterior means (endpoints verified
  exact), and single-dimension traversals are rendered as standalone SVG
  grids and ASCII PGM files — text-friendly, no binary assets committed.
- **Deterministic end to end.** One seeded RNG stream drives data
  generation, weight init, batch order, and sampling noise, so two runs
  with the same seed produce bit-identical weights (tested). Weights save
  and load as plain JSON.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # numpy + pytest
.venv/bin/python -m pytest                  # run the test suite (22 tests)
python examples/demo.py                     # run the demo
```

Or use the CLI directly (after `pip install -e .`, or with `src` on
`PYTHONPATH`):

```bash
vaegen demo         # train 50 epochs, write sample SVGs + weights to outputs/
vaegen benchmark    # seeded correctness benchmark (6 gates)
```

## Example output

```text
VAE Image Generator — demo (synthetic 16x16 patterns, seed 42)
train images: 960  test images: 240  latent dim: 8  epochs: 50
negative ELBO: first epoch 142.37 -> last epoch 56.54
test reconstruction MSE: VAE 0.02166 | mean image 0.07955 | PCA-8 0.04248
wrote samples.svg, interpolation.svg, traversal.svg, sample_00.pgm, weights.json to outputs/
```

```text
VAE Image Generator — seeded benchmark
negative ELBO: 142.37 -> 56.54
test MSE: VAE 0.02166 | mean 0.07955 | PCA 0.04248 (PCA reported, not gated)
prior-sample diversity (mean per-pixel std): 0.1166
  PASS  elbo_improves
  PASS  beats_mean_baseline
  PASS  interpolation_endpoints_exact
  PASS  interpolation_smooth
  PASS  samples_diverse
  PASS  training_deterministic
ALL PASS
```

## Architecture

| Piece | Implementation |
|---|---|
| Data | 6 pattern families drawn in code, 16×16, seeded jitter + noise (`data.py`) |
| Encoder | 256 → 128 tanh → μ (8) and log σ² (8) (`model.py`) |
| Sampling | z = μ + σ·ε, ε ~ N(0, I) — reparameterization trick |
| Decoder | 8 → 128 tanh → 256 sigmoid (one logit per pixel) |
| Loss | Negative ELBO: summed BCE + KL to N(0, I), hand-derived gradients |
| Optimizer | Adam from scratch (β₁=0.9, β₂=0.999), minibatches of 64 |
| Baseline | PCA by SVD, 8 components (`pca.py`) |
| Rendering | ASCII PGM + SVG pixel grids (`render.py`) |

## Project structure

```text
vae-image-generator/
├── examples/demo.py          # one-command demo
├── src/vaegen/
│   ├── data.py               # synthetic pattern generator
│   ├── model.py              # VAE + Adam + JSON persistence
│   ├── pca.py                # PCA baseline (SVD)
│   ├── render.py             # PGM/SVG output, interpolation, traversal
│   ├── benchmark.py          # seeded gates
│   └── cli.py                # vaegen demo / benchmark
└── tests/                    # 22 tests (data, model, benchmark/CLI)
```

## Honest limitations

- MLP (not convolutional) VAE on 16×16 synthetic shapes: it demonstrates
  the ELBO, reparameterization, and latent geometry correctly; it does
  not generate realistic photos and makes no claim to.
- Reconstructions are posterior-mean decodes; prior samples are softer,
  as expected from a Gaussian prior with an 8-dim bottleneck.
- The PCA comparison is reported, not gated — on other data a linear
  model could win, and the benchmark would still pass on its other gates.

## License

MIT — see `LICENSE`.
