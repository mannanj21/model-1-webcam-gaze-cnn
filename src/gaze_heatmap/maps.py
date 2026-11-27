from __future__ import annotations

import numpy as np

from .contracts import GazeMap


def fixation_density_map(
    x: np.ndarray,
    y: np.ndarray,
    width: float,
    height: float,
    grid_size: int = 64,
    sigma: float = 1.25,
) -> GazeMap:
    """Bin valid stimulus-pixel coordinates and return a unit-mass density map."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if width <= 0 or height <= 0 or grid_size < 2:
        raise ValueError("screen dimensions and grid size must be positive")
    attempted = int(x.size)
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    histogram, _, _ = np.histogram2d(y[valid], x[valid], bins=grid_size, range=[[0, height], [0, width]])
    if valid.any() and sigma > 0:
        histogram = _gaussian_blur(histogram, sigma)
    mass = histogram.sum()
    if mass:
        histogram /= mass
    return GazeMap(histogram.astype(np.float32), int(valid.sum()), attempted)


def _gaussian_blur(array: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3 * sigma)))
    axis = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (axis / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(array, ((radius, radius), (radius, radius)), mode="edge")
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, horizontal)


def resize_mass_preserving(grid: np.ndarray, size: int) -> np.ndarray:
    """Pool a square map to an exact divisor-sized grid and retain unit mass."""
    grid = np.asarray(grid, dtype=np.float32)
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1] or grid.shape[0] % size:
        raise ValueError("input map must be square and divisible by target size")
    factor = grid.shape[0] // size
    result = grid.reshape(size, factor, size, factor).sum(axis=(1, 3))
    mass = result.sum()
    return result / mass if mass else result
