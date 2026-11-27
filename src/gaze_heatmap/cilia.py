"""Adapter for the downloaded Cilia et al. Tobii eye-tracking export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


RIGHT_X = "Point of Regard Right X [px]"
RIGHT_Y = "Point of Regard Right Y [px]"
LEFT_X = "Point of Regard Left X [px]"
LEFT_Y = "Point of Regard Left Y [px]"
REQUIRED = {"Participant", "Trial", "Stimulus", "Category Group", RIGHT_X, RIGHT_Y}


def prepare_cilia(
    source_dir: str | Path,
    output: str | Path,
    screen_width: int = 1280,
    screen_height: int = 1024,
    chunk_size: int = 100_000,
) -> dict:
    """Convert raw Cilia session exports into the project recording contract.

    The output retains known-participant rows tagged as `Eye`, including rows
    with invalid coordinates, so coverage is visible downstream. A recording
    is one participant/session/trial/stimulus combination.
    """
    source_dir = Path(source_dir)
    metadata_path = source_dir / "Metadata_Participants.csv"
    recordings_dir = source_dir / "Eye-tracking Output"
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing prepared dataset: {output}")
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("screen dimensions must be positive")
    if not metadata_path.is_file() or not recordings_dir.is_dir():
        raise FileNotFoundError("expected Metadata_Participants.csv and Eye-tracking Output/ under source_dir")
    metadata = pd.read_csv(metadata_path, dtype={"ParticipantID": "string"})
    if {"ParticipantID", "Class"} - set(metadata.columns):
        raise ValueError("metadata requires ParticipantID and Class")
    if metadata.ParticipantID.duplicated().any() or metadata.Class.isna().any():
        raise ValueError("metadata has duplicate participant IDs or missing classes")
    labels = dict(zip(metadata.ParticipantID.astype(str), metadata.Class.astype(str)))
    source_files = sorted(recordings_dir.glob("*.csv"), key=lambda item: int(item.stem))
    if not source_files:
        raise FileNotFoundError("no session CSV files found")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"raw_rows": 0, "known_participant_rows": 0, "eye_rows": 0, "canonical_rows": 0, "valid_coordinate_rows": 0}
    first_chunk = True
    for session_path in source_files:
        header = pd.read_csv(session_path, nrows=0).columns
        missing = REQUIRED - set(header)
        if missing:
            raise ValueError(f"{session_path.name} missing required columns: {sorted(missing)}")
        use_columns = list(REQUIRED | ({LEFT_X, LEFT_Y} & set(header)) | {"RecordingTime [ms]"})
        for raw in pd.read_csv(session_path, usecols=use_columns, chunksize=chunk_size, low_memory=False):
            counts["raw_rows"] += len(raw)
            participant = raw["Participant"].astype("string")
            known = participant.isin(labels)
            counts["known_participant_rows"] += int(known.sum())
            eye = raw["Category Group"].eq("Eye")
            counts["eye_rows"] += int(eye.sum())
            selected = raw.loc[known & eye].copy()
            if selected.empty:
                continue
            selected_participant = participant.loc[selected.index].astype(str)
            x = _binocular(selected, RIGHT_X, LEFT_X)
            y = _binocular(selected, RIGHT_Y, LEFT_Y)
            valid = x.notna() & y.notna() & (x >= 0) & (x < screen_width) & (y >= 0) & (y < screen_height)
            trial = selected["Trial"].fillna("NO_TRIAL").astype(str)
            stimulus = selected["Stimulus"].fillna("NO_STIMULUS").astype(str)
            canonical = pd.DataFrame({
                "participant_id": selected_participant.to_numpy(),
                "recording_id": (session_path.stem + ":" + trial).to_numpy(),
                "experiment_id": stimulus.to_numpy(),
                "x": x.to_numpy(), "y": y.to_numpy(), "valid": valid.to_numpy(),
                "timestamp_ms": pd.to_numeric(selected.get("RecordingTime [ms]"), errors="coerce").to_numpy(),
                "screen_width": screen_width, "screen_height": screen_height,
                "label": selected_participant.map(labels).to_numpy(),
            })
            canonical.to_csv(output, index=False, mode="w" if first_chunk else "a", header=first_chunk)
            first_chunk = False
            counts["canonical_rows"] += len(canonical)
            counts["valid_coordinate_rows"] += int(valid.sum())
    if first_chunk:
        raise ValueError("no known eye rows were found in source data")
    manifest = {
        "adapter": "cilia-v1", "source_dir": source_dir.name, "source_session_files": len(source_files),
        "metadata_participants": int(len(metadata)), "label_counts": {str(key): int(value) for key, value in metadata.Class.value_counts().items()},
        "coordinate_frame": {"width": screen_width, "height": screen_height, "unit": "pixels", "valid_rule": "0 <= x < width and 0 <= y < height"},
        **counts,
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _binocular(frame: pd.DataFrame, right: str, left: str) -> pd.Series:
    right_values = pd.to_numeric(frame[right], errors="coerce")
    left_values = pd.to_numeric(frame[left], errors="coerce") if left in frame else pd.Series(np.nan, index=frame.index)
    both = right_values.notna() & left_values.notna()
    return right_values.where(right_values.notna(), left_values).where(~both, (right_values + left_values) / 2)
