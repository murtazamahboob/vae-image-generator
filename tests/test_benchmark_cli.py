"""Benchmark, rendering, and CLI tests."""

import numpy as np

from vaegen.benchmark import run_benchmark
from vaegen.cli import main
from vaegen.data import make_dataset
from vaegen.model import VAE
from vaegen.pca import PCABaseline
from vaegen.render import grid_to_svg, interpolate, to_pgm, traverse


def test_benchmark_all_gates_pass():
    result = run_benchmark()
    assert result["all_pass"], result["gates"]
    assert result["vae_test_mse"] < result["mean_image_mse"]
    assert result["loss_last_epoch"] < result["loss_first_epoch"]


def test_pca_reconstructs_better_than_mean():
    x_train, _, x_test, _ = make_dataset()
    pca = PCABaseline(n_components=8).fit(x_train)
    mean = x_train.mean(axis=0, keepdims=True)
    mean_mse = float(np.mean((x_test - mean) ** 2))
    assert pca.mse(x_test) < mean_mse


def test_pgm_format():
    text = to_pgm(np.zeros(256))
    lines = text.splitlines()
    assert lines[0] == "P2" and lines[1] == "16 16" and lines[2] == "255"
    assert len(lines) == 3 + 16


def test_svg_grid_format():
    svg = grid_to_svg(np.zeros((4, 256)), cols=2)
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")


def test_interpolation_endpoints_and_shape():
    _, _, x_test, _ = make_dataset()
    model = VAE(seed=42)
    path = interpolate(model, x_test[0], x_test[1], steps=8)
    assert path.shape == (8, 256)
    assert np.allclose(path[0], model.reconstruct(x_test[0:1])[0])
    assert np.allclose(path[-1], model.reconstruct(x_test[1:2])[0])


def test_traversal_shape():
    _, _, x_test, _ = make_dataset()
    model = VAE(seed=42)
    sweep = traverse(model, x_test[0], dim=0)
    assert sweep.shape == (5, 256)


def test_cli_benchmark_exit_code(capsys):
    assert main(["benchmark"]) == 0
    assert "ALL PASS" in capsys.readouterr().out


def test_cli_demo_writes_outputs(tmp_path):
    out = tmp_path / "outputs"
    assert main(["demo", "--out", str(out)]) == 0
    for name in ("samples.svg", "interpolation.svg", "traversal.svg",
                 "sample_00.pgm", "weights.json", "demo_report.txt"):
        assert (out / name).is_file(), name
    report = (out / "demo_report.txt").read_text(encoding="utf-8")
    assert "test reconstruction MSE" in report
