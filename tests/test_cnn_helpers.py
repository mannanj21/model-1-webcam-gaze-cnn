import pandas as pd
import pytest

from gaze_heatmap.cnn import _child_metrics, _stratified_child_holdout
from gaze_heatmap.settings import TrainingConfig


def test_cnn_child_metrics_are_computed_at_child_level():
    result = _child_metrics([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.9])
    assert result["roc_auc"] == 1
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]


def test_cnn_split_is_child_disjoint_and_stratified():
    records = pd.DataFrame(
        {
            "participant_id": ["t1", "t2", "t3", "t4", "a1", "a2", "a3", "a4"],
            "label": ["TD", "TD", "TD", "TD", "ASD", "ASD", "ASD", "ASD"],
        }
    )
    train, test = _stratified_child_holdout(records, TrainingConfig())
    assert not train & test
    assert len(test) == 2


def test_cnn_split_requires_two_children_per_class():
    with pytest.raises(ValueError):
        _stratified_child_holdout(pd.DataFrame({"participant_id": ["a", "b", "c"], "label": ["ASD", "TD", "TD"]}), TrainingConfig())


def test_compact_cnn_has_expected_output_shape():
    import torch
    from gaze_heatmap.cnn import build_cnn

    assert tuple(build_cnn("compact")(torch.zeros((2, 1, 64, 64))).shape) == (2, 1)


def test_cnn_fit_helper_encodes_labels(tmp_path):
    import numpy as np
    from dataclasses import replace
    from gaze_heatmap.cnn import _fit_cnn

    records = pd.DataFrame({
        "participant_id": ["t1", "t2", "a1", "a2"],
        "label": ["TD", "TD", "ASD", "ASD"],
        "map_64": [np.full((64, 64), 1 / 4096, dtype=np.float32) for _ in range(4)],
    })
    model = _fit_cnn(records, replace(TrainingConfig(), cnn_epochs=1, cnn_batch_size=4), "compact", "cpu", 1)
    assert model is not None
