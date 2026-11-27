import pandas as pd

from gaze_heatmap.frontiers import FEATURE_COLUMNS, build_frontiers_cnn_lstm, frontiers_feature_rows


def _rows():
    return pd.DataFrame({
        "participant_id": ["one", "one", "one", "one"],
        "recording_id": ["Trial002", "Trial002", "Trial003", "Trial003"],
        "timestamp_ms": [0, 10, 0, 20],
        "screen_width": [100, 100, 100, 100],
        "screen_height": [100, 100, 100, 100],
        "x": [10, 20, 30, 40], "y": [10, 30, 50, 70],
        "valid": [True, True, True, False], "label": ["TD"] * 4,
    })


def test_feature_contract_uses_only_valid_rows_and_is_webcam_reproducible():
    rows = frontiers_feature_rows(_rows())
    assert list(rows.columns) == ["participant_id", "recording_id", "label", *FEATURE_COLUMNS]
    assert len(rows) == 3
    assert rows.tracking_ratio.tolist() == [1.0, 1.0, 0.5]
    assert rows.trial_code.tolist() == [0.0, 0.0, 1.0]


def test_frontiers_model_preserves_one_lstm_timestep():
    import torch

    model = build_frontiers_cnn_lstm()
    assert model(torch.zeros((2, 1, len(FEATURE_COLUMNS)))).shape == (2, 1)
