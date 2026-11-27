import pandas as pd

from gaze_heatmap.classifier import _stratified_child_folds
from gaze_heatmap.settings import TrainingConfig


def test_outer_folds_are_disjoint_and_cover_each_child_once():
    children = pd.DataFrame({"participant_id": [f"a{i}" for i in range(4)] + [f"t{i}" for i in range(4)], "label": ["ASD"] * 4 + ["TD"] * 4})
    folds = _stratified_child_folds(children, TrainingConfig(), 4)
    assert set().union(*folds) == set(children.participant_id)
    assert sum(len(fold) for fold in folds) == len(children)
    assert all(len(fold) == 2 for fold in folds)
