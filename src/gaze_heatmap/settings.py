from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    grid_size: int = 64
    baseline_grid_size: int = 16
    gaussian_sigma: float = 1.25
    min_valid_samples: int = 20
    seed: int = 2026
    positive_label: str = "ASD"
    negative_label: str = "TD"
    cnn_epochs: int = 40
    cnn_batch_size: int = 16
    cnn_learning_rate: float = 0.001
    cnn_architecture: str = "legacy"
    # Frontiers-inspired tabular CNN-LSTM.  These deliberately omit CARS and
    # proprietary tracker-only fields so the identical schema can be emitted
    # by the local webcam capture flow.
    frontiers_epochs: int = 20
    frontiers_batch_size: int = 32
    frontiers_learning_rate: float = 0.001
    frontiers_early_stopping_patience: int = 5
    jmir_epochs: int = 12
    jmir_batch_size: int = 16
    jmir_learning_rate: float = 0.001
    jmir_image_size: int = 256
    jmir_augmentation_copies: int = 5
