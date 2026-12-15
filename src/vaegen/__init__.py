"""VAE image generator from scratch (pure NumPy, offline, deterministic)."""

from .benchmark import run_benchmark, train_default
from .data import PATTERN_NAMES, make_dataset, mean_image_mse
from .model import VAE
from .pca import PCABaseline
from .render import grid_to_svg, interpolate, to_pgm, traverse

__all__ = [
    "VAE",
    "PCABaseline",
    "PATTERN_NAMES",
    "make_dataset",
    "mean_image_mse",
    "run_benchmark",
    "train_default",
    "grid_to_svg",
    "interpolate",
    "to_pgm",
    "traverse",
]
__version__ = "1.0.0"
