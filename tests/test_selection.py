import pandas as pd

from gaze_heatmap.selection import select_recording_prefix


def test_select_recording_prefix_writes_reproducible_subset(tmp_path):
    source = tmp_path / "all.csv"
    pd.DataFrame({
        "participant_id": ["a", "b", "c"], "recording_id": ["6:T", "6:T", "7:T"], "experiment_id": ["x", "x", "x"],
        "label": ["ASD", "TD", "TD"], "valid": [True, False, True],
    }).to_csv(source, index=False)
    output = tmp_path / "selected.csv"
    result = select_recording_prefix(source, output, "6:")
    assert result["participants_by_label"] == {"ASD": 1, "TD": 1}
    assert result["valid_rows"] == 1
    assert len(pd.read_csv(output)) == 2
