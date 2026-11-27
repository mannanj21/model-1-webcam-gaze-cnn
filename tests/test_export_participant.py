import json

import pandas as pd

from gaze_heatmap.cli import main


def test_export_participant_strips_training_label(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    output = tmp_path / "payload.json"
    pd.DataFrame({"participant_id": ["child"], "recording_id": ["r"], "experiment_id": ["e"], "x": [1], "y": [2], "label": ["ASD"]}).to_csv(source, index=False)
    monkeypatch.setattr("sys.argv", ["gaze-heatmap", "export-participant", "--input", str(source), "--participant-id", "child", "--output", str(output)])
    main()
    payload = json.loads(output.read_text())
    assert payload["records"][0]["participant_id"] == "child"
    assert "label" not in payload["records"][0]
