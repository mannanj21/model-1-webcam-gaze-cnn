import pandas as pd

from gaze_heatmap.jmir import build_jmir_cnn, render_scanpath, scanpath_records
from gaze_heatmap.settings import TrainingConfig


def _samples():
    return pd.DataFrame({
        "participant_id": ["one"] * 4, "recording_id": ["Trial002"] * 4,
        "experiment_id": ["stimulus"] * 4, "timestamp_ms": [0, 10, 20, 30],
        "screen_width": [100] * 4, "screen_height": [100] * 4,
        "x": [10, 20, 60, 80], "y": [10, 30, 50, 80],
        "valid": [True, True, True, False], "label": ["TD"] * 4,
    })


def test_velocity_scanpath_is_a_nonempty_mirrored_image():
    image = render_scanpath(_samples(), 32)
    assert image.shape == (32, 32)
    assert image.max() > 0


def test_scanpath_records_and_cnn_shapes():
    import torch
    records = scanpath_records(_samples(), TrainingConfig(min_valid_samples=2, jmir_image_size=32))
    assert len(records) == 1
    assert records.iloc[0].image.shape == (32, 32)
    assert build_jmir_cnn()(torch.zeros((2, 1, 32, 32))).shape == (2, 1)
