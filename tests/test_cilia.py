import json

import pandas as pd

from gaze_heatmap.cilia import prepare_cilia


def test_prepare_cilia_joins_labels_and_marks_invalid_samples(tmp_path):
    source = tmp_path / "cilia"
    exports = source / "Eye-tracking Output"
    exports.mkdir(parents=True)
    pd.DataFrame({"ParticipantID": ["1", "2"], "Class": ["ASD", "TD"]}).to_csv(source / "Metadata_Participants.csv", index=False)
    pd.DataFrame({
        "Participant": ["1", "1", "unknown"], "Trial": ["T", "T", "T"], "Stimulus": ["S", "S", "S"], "Category Group": ["Eye", "Eye", "Eye"],
        "Point of Regard Right X [px]": [10, 1000, 10], "Point of Regard Right Y [px]": [20, 20, 20],
        "Point of Regard Left X [px]": [12, 1002, 12], "Point of Regard Left Y [px]": [22, 22, 22], "RecordingTime [ms]": [1, 2, 3],
    }).to_csv(exports / "1.csv", index=False)
    output = tmp_path / "prepared.csv"
    manifest = prepare_cilia(source, output, screen_width=100, screen_height=100)
    prepared = pd.read_csv(output)
    assert prepared.label.tolist() == ["ASD", "ASD"]
    assert prepared.valid.tolist() == [True, False]
    assert prepared.x.iloc[0] == 11
    assert manifest["valid_coordinate_rows"] == 1
    assert json.loads(output.with_suffix(".csv.manifest.json").read_text())["adapter"] == "cilia-v1"
