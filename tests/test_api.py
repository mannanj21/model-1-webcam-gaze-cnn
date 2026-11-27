import pytest

from gaze_heatmap.api import create_app


def test_api_rejects_unknown_model_type(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="model_type"):
        create_app(model, "unknown")
