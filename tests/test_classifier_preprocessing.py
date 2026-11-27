import pandas as pd
import pytest

from gaze_heatmap.classifier import recording_features
from gaze_heatmap.settings import TrainingConfig


def _rows(valid=True, label="ASD"):
    return pd.DataFrame(
        {
            "participant_id": ["child"] * 25, "recording_id": ["r1"] * 25, "experiment_id": ["task"] * 25,
            "x": list(range(25)), "y": [10] * 25, "screen_width": [100] * 25, "screen_height": [100] * 25,
            "valid": [valid] * 25, "label": [label] * 25,
        }
    )


def test_all_invalid_recording_is_retained_as_unusable_with_coverage():
    records = recording_features(_rows(valid=False), TrainingConfig(min_valid_samples=20))
    assert len(records) == 1
    assert records.iloc[0].attempted_samples == 25
    assert records.iloc[0].valid_samples == 0
    assert not records.iloc[0].usable
    assert records.iloc[0].map_64.sum() == 0


def test_recording_rejects_conflicting_training_labels():
    frame = _rows()
    frame.loc[0, "label"] = "TD"
    with pytest.raises(ValueError, match="conflicting labels"):
        recording_features(frame, TrainingConfig())
