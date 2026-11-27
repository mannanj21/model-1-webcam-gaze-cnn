from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
import pytest

from gaze_heatmap.classifier import predict_recordings, recording_features
from gaze_heatmap.settings import TrainingConfig


class ConstantProbabilityModel:
    def predict_proba(self, matrix):
        return np.column_stack((np.full(len(matrix), 0.25), np.full(len(matrix), 0.75)))


def test_checkpoint_reload_reproduces_recording_score_and_map(tmp_path):
    config = TrainingConfig(min_valid_samples=2)
    raw = pd.DataFrame(
        {
            "participant_id": ["held-out"] * 3, "recording_id": ["r1"] * 3, "experiment_id": ["task"] * 3,
            "x": [10, 20, 30], "y": [40, 50, 60], "screen_width": [100] * 3, "screen_height": [100] * 3,
        }
    )
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": ConstantProbabilityModel(), "config": asdict(config), "checkpoint_id": "fixture-fold-1"}, model_path)
    expected_map = recording_features(raw, config).iloc[0].map_64.copy()
    first = predict_recordings(raw, model_path)
    second = predict_recordings(raw, model_path)
    reloaded_map = recording_features(raw, config).iloc[0].map_64
    assert np.array_equal(expected_map, reloaded_map)
    assert first.recording_scores == second.recording_scores == [0.75]
    assert first.child_score == second.child_score == 0.75
    assert first.checkpoint_id == "fixture-fold-1"


def test_prediction_rejects_multiple_participants(tmp_path):
    config = TrainingConfig(min_valid_samples=1)
    frame = pd.DataFrame({
        "participant_id": ["a", "b"], "recording_id": ["r", "r"], "experiment_id": ["e", "e"],
        "x": [1, 1], "y": [1, 1], "screen_width": [10, 10], "screen_height": [10, 10],
    })
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": ConstantProbabilityModel(), "config": asdict(config), "checkpoint_id": "fixture"}, model_path)
    with pytest.raises(ValueError, match="exactly one participant"):
        predict_recordings(frame, model_path)
