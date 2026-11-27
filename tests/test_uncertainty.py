import pandas as pd

from gaze_heatmap.uncertainty import stratified_bootstrap_intervals


def test_stratified_bootstrap_returns_bounded_intervals():
    scores = pd.DataFrame({
        "participant_id": ["a1", "a2", "t1", "t2"], "label": ["ASD", "ASD", "TD", "TD"],
        "recording_score": [0.9, 0.8, 0.2, 0.1],
    })
    result = stratified_bootstrap_intervals(scores, replicates=100, seed=1)
    assert result["children"] == {"positive": 2, "negative": 2}
    assert result["intervals_95"]["roc_auc"] == {"lower": 1.0, "upper": 1.0}
