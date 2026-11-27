from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def select_recording_prefix(
    input_path: str | Path,
    output_path: str | Path,
    prefix: str,
    chunk_size: int = 200_000,
) -> dict:
    """Materialize a transparent recording-ID prefix subset without overwriting it."""
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing selection: {output_path}")
    if not prefix:
        raise ValueError("recording prefix is required")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first = True
    participants: dict[str, str] = {}
    rows = valid_rows = recordings = 0
    seen_recordings: set[tuple[str, str, str]] = set()
    for chunk in pd.read_csv(input_path, chunksize=chunk_size, dtype={"participant_id": "string", "recording_id": "string", "experiment_id": "string", "label": "string"}):
        selected = chunk[chunk.recording_id.str.startswith(prefix, na=False)].copy()
        if selected.empty:
            continue
        selected.to_csv(output_path, index=False, mode="w" if first else "a", header=first)
        first = False
        rows += len(selected)
        valid_rows += int(selected.valid.astype(bool).sum())
        participants.update(dict(zip(selected.participant_id.astype(str), selected.label.astype(str))))
        seen_recordings.update(map(tuple, selected[["participant_id", "recording_id", "experiment_id"]].drop_duplicates().astype(str).to_numpy()))
    if first:
        raise ValueError(f"no recordings begin with {prefix!r}")
    labels = pd.Series(participants).value_counts().to_dict()
    manifest = {
        "input_filename": input_path.name, "selection": {"recording_id_prefix": prefix},
        "rows": rows, "valid_rows": valid_rows, "participants": len(participants),
        "participants_by_label": {str(label): int(count) for label, count in labels.items()},
        "recordings": len(seen_recordings),
    }
    output_path.with_suffix(output_path.suffix + ".selection.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def select_recording_prefixes(input_path: str | Path, output_path: str | Path, prefixes: list[str], chunk_size: int = 200_000) -> dict:
    """Materialize a union of named protocol sessions without overwriting it."""
    input_path, output_path = Path(input_path), Path(output_path)
    prefixes = [item for item in prefixes if item]
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing selection: {output_path}")
    if not prefixes:
        raise ValueError("at least one recording prefix is required")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first = True; participants: dict[str, str] = {}; rows = valid_rows = 0; seen_recordings: set[tuple[str, str, str]] = set()
    for chunk in pd.read_csv(input_path, chunksize=chunk_size, dtype={"participant_id": "string", "recording_id": "string", "experiment_id": "string", "label": "string"}):
        selected = chunk[chunk.recording_id.str.startswith(tuple(prefixes), na=False)].copy()
        if selected.empty:
            continue
        selected.to_csv(output_path, index=False, mode="w" if first else "a", header=first); first = False
        rows += len(selected); valid_rows += int(selected.valid.astype(bool).sum())
        participants.update(dict(zip(selected.participant_id.astype(str), selected.label.astype(str))))
        seen_recordings.update(map(tuple, selected[["participant_id", "recording_id", "experiment_id"]].drop_duplicates().astype(str).to_numpy()))
    if first:
        raise ValueError(f"no recordings begin with any of {prefixes!r}")
    labels = pd.Series(participants).value_counts().to_dict()
    manifest = {"input_filename": input_path.name, "selection": {"recording_id_prefixes": prefixes}, "rows": rows, "valid_rows": valid_rows, "participants": len(participants), "participants_by_label": {str(label): int(count) for label, count in labels.items()}, "recordings": len(seen_recordings)}
    output_path.with_suffix(output_path.suffix + ".selection.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
