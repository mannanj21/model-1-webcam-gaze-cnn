"""Local-only webcam gaze-session storage and calibration utilities.

The browser extracts face/iris features locally and sends only numeric features
to this module.  Raw camera frames are neither accepted nor persisted.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

from .classifier import recording_features
from .cnn import predict_cnn_recordings
from .contracts import ClassifierResult
from .settings import TrainingConfig


CALIBRATION_TARGETS = {
    "top_left": (0.08, 0.08), "top_center": (0.50, 0.08), "top_right": (0.92, 0.08),
    "middle_left": (0.08, 0.50), "center": (0.50, 0.50), "middle_right": (0.92, 0.50),
    "bottom_left": (0.08, 0.92), "bottom_center": (0.50, 0.92), "bottom_right": (0.92, 0.92),
}
SESSION_RECORDINGS = tuple(f"Trial{number:03d}" for number in range(2, 20))
# Webcam calibration is a research/demo quality gate, not a clinical metric.
MAX_NORMALIZED_CALIBRATION_RMSE = 0.18
MIN_CALIBRATION_OBSERVATIONS_PER_TARGET = 8
MIN_USABLE_RECORDINGS_FOR_WEBCAM_SCORE = 15
MIN_VALID_SAMPLE_FRACTION_FOR_WEBCAM_SCORE = 0.60


@dataclass
class WebcamSession:
    session_id: str
    participant_id: str
    screen_width: int
    screen_height: int
    created_at_ms: int
    calibration_observations: dict[str, list[list[float]]] = field(default_factory=dict)
    calibration: dict | None = None
    samples: list[dict] = field(default_factory=list)


def _validate_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError(f"{field_name} must use only letters, digits, underscore, or hyphen")
    return value


def _features(values: list[float]) -> np.ndarray:
    feature = np.asarray(values, dtype=float)
    if feature.ndim != 1 or len(feature) < 4 or len(feature) > 32 or not np.isfinite(feature).all():
        raise ValueError("features must be a finite numeric vector with 4 to 32 values")
    return feature


def _design(features: np.ndarray) -> np.ndarray:
    return np.column_stack([features, np.ones(len(features))])


def _idw_predict(feature: np.ndarray, mean: np.ndarray, scale: np.ndarray, centers: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Predict normalized screen coordinates with a calibration-grid interpolator."""
    normalized = (feature - mean) / scale
    distances = np.linalg.norm(centers - normalized[None, :], axis=1)
    weights = 1.0 / np.maximum(distances, 1e-5) ** 2
    return (weights[:, None] * targets).sum(axis=0) / weights.sum()


class WebcamSessionStore:
    """File-backed sessions rooted at a caller-selected local directory."""

    def __init__(self, output_root: str | Path, checkpoint_path: str | Path) -> None:
        self.output_root = Path(output_root)
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"CNN checkpoint not found: {self.checkpoint_path}")
        self.sessions: dict[str, WebcamSession] = {}

    def start(self, participant_id: str, screen_width: int, screen_height: int) -> dict:
        participant_id = _validate_identifier(participant_id, "participant_id")
        if screen_width < 320 or screen_height < 240:
            raise ValueError("screen dimensions are implausibly small")
        session = WebcamSession(uuid.uuid4().hex, participant_id, int(screen_width), int(screen_height), int(time() * 1000))
        self.sessions[session.session_id] = session
        return {"session_id": session.session_id, "targets": CALIBRATION_TARGETS, "recordings": list(SESSION_RECORDINGS)}

    def _session(self, session_id: str) -> WebcamSession:
        try:
            return self.sessions[session_id]
        except KeyError as exc:
            raise ValueError("unknown or expired webcam session") from exc

    def observe_calibration(self, session_id: str, target: str, features: list[float]) -> dict:
        session = self._session(session_id)
        if target not in CALIBRATION_TARGETS:
            raise ValueError("unknown calibration target")
        session.calibration_observations.setdefault(target, []).append(_features(features).tolist())
        return {"target": target, "observations": len(session.calibration_observations[target])}

    def complete_calibration(self, session_id: str) -> dict:
        session = self._session(session_id)
        missing = [target for target in CALIBRATION_TARGETS if len(session.calibration_observations.get(target, [])) < MIN_CALIBRATION_OBSERVATIONS_PER_TARGET]
        if missing:
            raise ValueError(f"insufficient calibration observations for: {', '.join(missing)}")
        feature_rows, targets = [], []
        validation_features, validation_targets = [], []
        expected_size = None
        for target, normalized_xy in CALIBRATION_TARGETS.items():
            observations = np.asarray(session.calibration_observations[target], dtype=float)
            if expected_size is None:
                expected_size = observations.shape[1]
            if observations.shape[1] != expected_size:
                raise ValueError("calibration feature dimensions are inconsistent")
            held_out = max(2, len(observations) // 4)
            feature_rows.append(observations[:-held_out])
            targets.append(np.repeat(np.asarray(normalized_xy, dtype=float)[None], len(observations) - held_out, axis=0))
            validation_features.append(observations[-held_out:])
            validation_targets.append(np.repeat(np.asarray(normalized_xy, dtype=float)[None], held_out, axis=0))
        x, y = np.vstack(feature_rows), np.vstack(targets)
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-6] = 1.0
        normalized_x = (x - mean) / scale
        centers = np.vstack([normalized_x[y[:, 0] == point[0]][:][np.isclose(y[y[:, 0] == point[0], 1], point[1])].mean(axis=0) for point in CALIBRATION_TARGETS.values()])
        target_grid = np.asarray(list(CALIBRATION_TARGETS.values()), dtype=float)
        validation_x, validation_y = np.vstack(validation_features), np.vstack(validation_targets)
        predictions = np.vstack([_idw_predict(row, mean, scale, centers, target_grid) for row in validation_x])
        rmse = float(np.sqrt(np.mean((predictions - validation_y) ** 2)))
        accepted = bool(np.isfinite(rmse) and rmse <= MAX_NORMALIZED_CALIBRATION_RMSE)
        quality = "good" if accepted else "rejected"
        session.calibration = {
            "method": "inverse_distance_calibration_grid_v1",
            "feature_count": int(x.shape[1]), "feature_mean": mean.tolist(), "feature_scale": scale.tolist(),
            "feature_centers": centers.tolist(), "target_grid": target_grid.tolist(),
            "held_out_normalized_rmse": rmse, "accepted": accepted, "quality": quality,
            "observations_per_target": {target: len(session.calibration_observations[target]) for target in CALIBRATION_TARGETS},
        }
        return session.calibration

    def add_sample(self, session_id: str, recording_id: str, timestamp_ms: int, features: list[float] | None, valid: bool) -> dict:
        session = self._session(session_id)
        if recording_id not in SESSION_RECORDINGS:
            raise ValueError("recording_id is not part of the fixed 18-recording session")
        if not isinstance(timestamp_ms, int) or timestamp_ms < 0:
            raise ValueError("timestamp_ms must be a non-negative integer")
        row = {"participant_id": session.participant_id, "recording_id": recording_id, "experiment_id": "webcam_session_6_substitute", "timestamp_ms": timestamp_ms, "screen_width": session.screen_width, "screen_height": session.screen_height, "valid": False, "x": np.nan, "y": np.nan}
        if valid and features is not None and session.calibration and session.calibration["accepted"]:
            feature = _features(features)
            if len(feature) != session.calibration["feature_count"]:
                raise ValueError("sample feature dimensions do not match calibration")
            xy = _idw_predict(feature, np.asarray(session.calibration["feature_mean"]), np.asarray(session.calibration["feature_scale"]), np.asarray(session.calibration["feature_centers"]), np.asarray(session.calibration["target_grid"]))
            x, y = float(xy[0] * session.screen_width), float(xy[1] * session.screen_height)
            if np.isfinite(x) and np.isfinite(y) and 0 <= x < session.screen_width and 0 <= y < session.screen_height:
                row.update({"valid": True, "x": x, "y": y})
        session.samples.append(row)
        return {"accepted": bool(row["valid"]), "sample_count": len(session.samples)}

    def complete(self, session_id: str, device: str = "cpu") -> dict:
        session = self._session(session_id)
        if not session.calibration or not session.calibration["accepted"]:
            raise ValueError("calibration was not accepted")
        frame = pd.DataFrame(session.samples)
        if frame.empty:
            raise ValueError("session contains no gaze samples")
        output = self.output_root / session.session_id
        if output.exists():
            raise FileExistsError(f"refusing to overwrite session output: {output}")
        output.mkdir(parents=True)
        csv_path = output / "webcam_gaze_samples.csv"
        frame.to_csv(csv_path, index=False)
        records = recording_features(frame, TrainingConfig(**_checkpoint_config(self.checkpoint_path)))
        maps = [{"recording_id": row.recording_id, "experiment_id": row.experiment_id, "valid_samples": int(row.valid_samples), "attempted_samples": int(row.attempted_samples), "usable": bool(row.usable), "map": row.map_64.tolist() if row.usable else None} for row in records.itertuples(index=False)]
        coverage = frame.groupby("recording_id").valid.agg(["count", "sum"]).rename(columns={"count": "attempted_samples", "sum": "valid_samples"}).reset_index().to_dict(orient="records")
        usable_count = int(records.usable.sum())
        valid_fraction = float(frame.valid.mean())
        if usable_count < MIN_USABLE_RECORDINGS_FOR_WEBCAM_SCORE or valid_fraction < MIN_VALID_SAMPLE_FRACTION_FOR_WEBCAM_SCORE:
            result = ClassifierResult("unavailable", [], None, usable_count, len(records), _checkpoint_id(self.checkpoint_path), f"webcam capture quality insufficient: {usable_count}/18 usable recordings and {valid_fraction:.0%} valid samples; require at least {MIN_USABLE_RECORDINGS_FOR_WEBCAM_SCORE}/18 and {MIN_VALID_SAMPLE_FRACTION_FOR_WEBCAM_SCORE:.0%}")
        else:
            result = _predict_checkpoint(frame, self.checkpoint_path, device)
        warning = None
        payload = {**asdict(result), "input_source": "webcam_calibrated_screen_gaze", "clinical_use": False, "calibration_quality": session.calibration["quality"], "warning": warning, "disclaimer": "Experimental webcam-derived score; not a clinical diagnosis or autism probability."}
        (output / "calibration.json").write_text(json.dumps(session.calibration, indent=2) + "\n", encoding="utf-8")
        (output / "capture_summary.json").write_text(json.dumps({"recordings": coverage, "total_samples": len(frame), "valid_samples": int(frame.valid.sum()), "valid_sample_fraction": valid_fraction, "usable_recordings": usable_count, "score_coverage_requirement": {"min_usable_recordings": MIN_USABLE_RECORDINGS_FOR_WEBCAM_SCORE, "min_valid_sample_fraction": MIN_VALID_SAMPLE_FRACTION_FOR_WEBCAM_SCORE}}, indent=2) + "\n", encoding="utf-8")
        (output / "gaze_maps.json").write_text(json.dumps({"recordings": maps}) + "\n", encoding="utf-8")
        (output / "prediction.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (output / "session_manifest.json").write_text(json.dumps({"session_id": session.session_id, "participant_id": session.participant_id, "created_at_ms": session.created_at_ms, "raw_video_saved": False, "stimulus_set": "webcam_session_6_substitute_v1"}, indent=2) + "\n", encoding="utf-8")
        return {"session_id": session.session_id, "output": str(output), **payload, "maps": maps, "calibration": session.calibration}


def _checkpoint_config(checkpoint_path: Path) -> dict:
    import torch

    return torch.load(checkpoint_path, map_location="cpu", weights_only=True)["config"]


def _checkpoint_id(checkpoint_path: Path) -> str:
    import torch

    return str(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["checkpoint_id"])


def _predict_checkpoint(frame: pd.DataFrame, checkpoint_path: Path, device: str):
    """Keep the webcam server compatible with both Model 1 checkpoint families."""
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_family") == "frontiers_webcam_cnn_lstm_v1":
        from .frontiers import predict_frontiers_cnn_lstm
        return predict_frontiers_cnn_lstm(frame, checkpoint_path, device)
    if checkpoint.get("model_family") == "jmir_scanpath_cnn_v1":
        from .jmir import predict_jmir_scanpath
        return predict_jmir_scanpath(frame, checkpoint_path, device)
    return predict_cnn_recordings(frame, checkpoint_path, device)
