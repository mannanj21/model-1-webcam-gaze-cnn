from pathlib import Path

import pytest

from gaze_heatmap.config import load_training_config


def test_loads_default_config():
    config = load_training_config(Path("configs/default.yaml"))
    assert config.grid_size == 64
    assert config.positive_label == "ASD"


def test_rejects_unknown_configuration(tmp_path):
    source = tmp_path / "bad.yaml"
    source.write_text("grid_szie: 64\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized"):
        load_training_config(source)
