"""Command-line interface: ``vaegen demo`` and ``vaegen benchmark``."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .benchmark import run_benchmark, train_default
from .data import mean_image_mse
from .pca import PCABaseline
from .render import grid_to_svg, interpolate, to_pgm, traverse


def _demo(out_dir: str) -> int:
    model, history, x_train, x_test = train_default()
    recon = model.reconstruct(x_test)
    vae_mse = float(np.mean((x_test - recon) ** 2))
    mean_mse = mean_image_mse(x_train, x_test)
    pca_mse = PCABaseline(n_components=model.latent_dim).fit(x_train).mse(x_test)

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(7)
    samples = model.sample(16, rng)
    with open(os.path.join(out_dir, "samples.svg"), "w", encoding="utf-8") as fh:
        fh.write(grid_to_svg(samples, cols=4))
    path = interpolate(model, x_test[0], x_test[1], steps=8)
    with open(os.path.join(out_dir, "interpolation.svg"), "w", encoding="utf-8") as fh:
        fh.write(grid_to_svg(path, cols=8))
    sweep = traverse(model, x_test[0], dim=0)
    with open(os.path.join(out_dir, "traversal.svg"), "w", encoding="utf-8") as fh:
        fh.write(grid_to_svg(sweep, cols=5))
    with open(os.path.join(out_dir, "sample_00.pgm"), "w", encoding="utf-8") as fh:
        fh.write(to_pgm(samples[0]))
    model.save_json(os.path.join(out_dir, "weights.json"))

    lines = [
        "VAE Image Generator — demo (synthetic 16x16 patterns, seed 42)",
        f"train images: {x_train.shape[0]}  test images: {x_test.shape[0]}  "
        f"latent dim: {model.latent_dim}  epochs: {len(history)}",
        f"negative ELBO: first epoch {history[0]:.2f} -> last epoch {history[-1]:.2f}",
        f"test reconstruction MSE: VAE {vae_mse:.5f} | mean image {mean_mse:.5f} | "
        f"PCA-{model.latent_dim} {pca_mse:.5f}",
        f"wrote samples.svg, interpolation.svg, traversal.svg, sample_00.pgm, "
        f"weights.json to {out_dir}/",
    ]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "demo_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report, end="")
    return 0


def _benchmark() -> int:
    result = run_benchmark()
    print("VAE Image Generator — seeded benchmark")
    print(f"negative ELBO: {result['loss_first_epoch']:.2f} -> {result['loss_last_epoch']:.2f}")
    print(f"test MSE: VAE {result['vae_test_mse']:.5f} | mean {result['mean_image_mse']:.5f} "
          f"| PCA {result['pca_test_mse']:.5f} (PCA reported, not gated)")
    print(f"prior-sample diversity (mean per-pixel std): {result['sample_std']:.4f}")
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("ALL PASS" if result["all_pass"] else "FAILURES PRESENT")
    return 0 if result["all_pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vaegen", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="train the VAE and write sample images")
    demo.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    sub.add_parser("benchmark", help="run the seeded correctness benchmark")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _demo(args.out)
    return _benchmark()


if __name__ == "__main__":
    sys.exit(main())
