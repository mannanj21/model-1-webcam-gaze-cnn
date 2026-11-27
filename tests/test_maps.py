import numpy as np
import pytest

from gaze_heatmap.maps import fixation_density_map, resize_mass_preserving


def test_map_is_unit_mass_and_uses_y_x_orientation():
    result = fixation_density_map(np.array([90.0]), np.array([10.0]), 100, 100, grid_size=10, sigma=0)
    assert result.valid_samples == 1
    assert result.grid.sum() == pytest.approx(1)
    assert result.grid[1, 9] == pytest.approx(1)


def test_invalid_samples_do_not_create_mass():
    result = fixation_density_map(np.array([-1.0, np.nan]), np.array([0.0, 0.0]), 100, 100)
    assert result.valid_samples == 0
    assert result.grid.sum() == 0


def test_resize_retains_mass():
    grid = np.ones((64, 64), dtype=np.float32) / 4096
    assert resize_mass_preserving(grid, 16).sum() == pytest.approx(1)
