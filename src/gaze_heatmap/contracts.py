from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


VIDEO_STATUSES = {"in_frame", "likely_off_screen", "unavailable"}


@dataclass(frozen=True)
class RecordingKey:
    participant_id: str
    recording_id: str
    experiment_id: str


@dataclass
class GazeMap:
    grid: np.ndarray
    valid_samples: int
    attempted_samples: int
    coordinate_system: str = "stimulus_pixels"

    def __post_init__(self) -> None:
        if self.grid.ndim != 2 or self.grid.shape[0] != self.grid.shape[1]:
            raise ValueError("gaze map must be a square 2D array")
        if not np.isfinite(self.grid).all() or (self.grid < 0).any():
            raise ValueError("gaze map must contain finite, non-negative values")
        if self.valid_samples < 0 or self.attempted_samples < self.valid_samples:
            raise ValueError("invalid coverage counts")


@dataclass
class ClassifierResult:
    status: Literal["ok", "unavailable"]
    recording_scores: list[float]
    child_score: float | None
    usable_recordings: int
    attempted_recordings: int
    checkpoint_id: str
    reason: str | None = None
