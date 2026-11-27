import pandas as pd

from gaze_heatmap.data import audit


def test_audit_reports_label_conflicts_and_experiment_counts():
    frame = pd.DataFrame(
        {
            "participant_id": ["a", "a", "b"],
            "recording_id": ["1", "1", "2"],
            "experiment_id": ["task", "task", "task"],
            "x": [1, 2, 3], "y": [1, 2, 3],
            "label": ["ASD", "ASD", "TD"], "valid": [True, False, True],
        }
    )
    result = audit(frame)
    assert result["participants_by_experiment_and_label"] == {"task::ASD": 1, "task::TD": 1}
    assert result["invalid_flagged_samples"] == 1
