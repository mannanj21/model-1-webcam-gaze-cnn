from __future__ import annotations

from pathlib import Path

from .settings import TrainingConfig


def load_training_config(path: str | Path | None = None) -> TrainingConfig:
    """Load only recognized classifier settings from YAML, rejecting misspellings."""
    if path is None:
        return TrainingConfig()
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("configuration files require PyYAML") from exc
    source = Path(path)
    values = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError("configuration root must be a mapping")
    labels = values.pop("labels", {})
    allowed = {
        "grid_size", "baseline_grid_size", "gaussian_sigma", "min_valid_samples", "seed",
        "cnn_epochs", "cnn_batch_size", "cnn_learning_rate", "cnn_architecture",
        "frontiers_epochs", "frontiers_batch_size", "frontiers_learning_rate", "frontiers_early_stopping_patience",
        "jmir_epochs", "jmir_batch_size", "jmir_learning_rate", "jmir_image_size", "jmir_augmentation_copies",
    }
    unknown = set(values) - allowed - {"test_size", "coordinate_columns"}
    if unknown:
        raise ValueError(f"unrecognized configuration key(s): {sorted(unknown)}")
    return TrainingConfig(
        **{key: values[key] for key in allowed & set(values)},
        positive_label=str(labels.get("positive", "ASD")),
        negative_label=str(labels.get("negative", "TD")),
    )
