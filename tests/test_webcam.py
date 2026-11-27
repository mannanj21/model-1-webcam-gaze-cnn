from pathlib import Path

import pytest

from gaze_heatmap.webcam import CALIBRATION_TARGETS, SESSION_RECORDINGS, WebcamSessionStore


def _store(tmp_path: Path) -> WebcamSessionStore:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"placeholder")
    return WebcamSessionStore(tmp_path / "runs", checkpoint)


def test_calibrated_session_emits_canonical_valid_sample(tmp_path):
    store = _store(tmp_path)
    started = store.start("webcam_demo", 1280, 1024)
    session_id = started["session_id"]
    for target, (x, y) in CALIBRATION_TARGETS.items():
        for _ in range(8):
            store.observe_calibration(session_id, target, [x, y, x * y, 1.0])
    calibration = store.complete_calibration(session_id)
    assert calibration["accepted"]
    sample = store.add_sample(session_id, SESSION_RECORDINGS[0], 100, [0.5, 0.5, 0.25, 1.0], True)
    assert sample["accepted"]
    row = store.sessions[session_id].samples[-1]
    assert set(row) == {"participant_id", "recording_id", "experiment_id", "timestamp_ms", "screen_width", "screen_height", "valid", "x", "y"}
    assert row["valid"] is True
    assert 0 <= row["x"] < 1280 and 0 <= row["y"] < 1024


def test_invalid_landmark_sample_is_kept_as_invalid(tmp_path):
    store = _store(tmp_path)
    session_id = store.start("webcam_demo", 1280, 1024)["session_id"]
    result = store.add_sample(session_id, SESSION_RECORDINGS[0], 100, None, False)
    assert not result["accepted"]
    row = store.sessions[session_id].samples[-1]
    assert row["valid"] is False


def test_calibration_requires_every_target(tmp_path):
    store = _store(tmp_path)
    session_id = store.start("webcam_demo", 1280, 1024)["session_id"]
    with pytest.raises(ValueError, match="insufficient calibration"):
        store.complete_calibration(session_id)


def test_webcam_start_endpoint_accepts_json_body(tmp_path):
    from gaze_heatmap.webcam_demo import create_webcam_app

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"placeholder")
    schema = create_webcam_app(checkpoint, tmp_path / "runs").openapi()
    body = schema["paths"]["/webcam/session/start"]["post"]["requestBody"]
    assert body["content"]["application/json"]["schema"]["$ref"].endswith("/StartRequest")
