"""Text-friendly image rendering: ASCII PGM files and SVG grids.

No binary assets are committed: every picture the demo produces is
written at runtime as an ASCII PGM (P2) or a standalone SVG with one
``<rect>`` per pixel, so outputs diff cleanly and open anywhere.
"""

from __future__ import annotations

import numpy as np

from .data import IMAGE_SIZE


def to_pgm(image: np.ndarray) -> str:
    """One flattened [0, 1] image -> ASCII PGM (P2) text."""
    grid = np.clip(image.reshape(IMAGE_SIZE, IMAGE_SIZE), 0.0, 1.0)
    pixels = np.round(grid * 255).astype(int)
    lines = ["P2", f"{IMAGE_SIZE} {IMAGE_SIZE}", "255"]
    lines += [" ".join(str(v) for v in row) for row in pixels]
    return "\n".join(lines) + "\n"


def grid_to_svg(images: np.ndarray, cols: int, cell: int = 6, gap: int = 2) -> str:
    """Tile flattened images into one standalone SVG (grayscale rects)."""
    n = images.shape[0]
    rows = (n + cols - 1) // cols
    tile = IMAGE_SIZE * cell
    width = cols * tile + (cols + 1) * gap
    height = rows * tile + (rows + 1) * gap
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#111"/>',
    ]
    for idx in range(n):
        r, c = divmod(idx, cols)
        ox = gap + c * (tile + gap)
        oy = gap + r * (tile + gap)
        grid = np.clip(images[idx].reshape(IMAGE_SIZE, IMAGE_SIZE), 0.0, 1.0)
        for y in range(IMAGE_SIZE):
            for x in range(IMAGE_SIZE):
                v = int(round(float(grid[y, x]) * 255))
                if v == 0:
                    continue
                parts.append(
                    f'<rect x="{ox + x * cell}" y="{oy + y * cell}" width="{cell}" '
                    f'height="{cell}" fill="rgb({v},{v},{v})"/>'
                )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def interpolate(model, x_a: np.ndarray, x_b: np.ndarray, steps: int = 8) -> np.ndarray:
    """Decode a straight line between two posterior means (endpoints included)."""
    mu_a, _ = model.encode(x_a.reshape(1, -1))
    mu_b, _ = model.encode(x_b.reshape(1, -1))
    alphas = np.linspace(0.0, 1.0, steps).reshape(-1, 1)
    path = (1 - alphas) * mu_a + alphas * mu_b
    return model.decode(path)


def traverse(model, x: np.ndarray, dim: int, values: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)) -> np.ndarray:
    """Decode one image's mean with a single latent dimension swept."""
    mu, _ = model.encode(x.reshape(1, -1))
    rows = []
    for v in values:
        z = mu.copy()
        z[0, dim] = v
        rows.append(model.decode(z)[0])
    return np.stack(rows)
