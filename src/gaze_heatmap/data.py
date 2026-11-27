from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"participant_id", "recording_id", "experiment_id", "x", "y"}


def read_recordings(path: str | Path, require_labels: bool = False) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("input must be CSV or Parquet")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if require_labels:
        missing.add("label") if "label" not in frame else None
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    for column in ("participant_id", "recording_id", "experiment_id"):
        if frame[column].isna().any():
            raise ValueError(f"{column} contains missing values")
        frame[column] = frame[column].astype(str)
    return frame


def audit(frame: pd.DataFrame) -> dict:
    keys = ["participant_id", "recording_id", "experiment_id"]
    result = {
        "rows": int(len(frame)),
        "participants": int(frame.participant_id.nunique()),
        "recordings": int(frame[keys].drop_duplicates().shape[0]),
        "experiments": int(frame.experiment_id.nunique()),
        "missing_coordinates": int(frame[["x", "y"]].isna().any(axis=1).sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
    }
    if "label" in frame:
        labels_per_child = frame.groupby("participant_id").label.nunique()
        result["labels"] = {str(k): int(v) for k, v in frame.label.value_counts().items()}
        result["conflicting_label_participants"] = int((labels_per_child > 1).sum())
        by_experiment = frame.groupby(["experiment_id", "label"], dropna=False).participant_id.nunique()
        result["participants_by_experiment_and_label"] = {
            f"{experiment}::{label}": int(count)
            for (experiment, label), count in by_experiment.items()
        }
    recording_sizes = frame.groupby(keys).size()
    result["recording_sample_count"] = {
        "min": int(recording_sizes.min()),
        "median": float(recording_sizes.median()),
        "max": int(recording_sizes.max()),
    }
    if "valid" in frame:
        valid = frame.valid.fillna(False).astype(bool)
        result["valid_flagged_samples"] = int(valid.sum())
        result["invalid_flagged_samples"] = int((~valid).sum())
    return result
