"""Participant-safe adaptation of the Cilia/JMIR velocity scanpath CNN."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_FAMILY = "jmir_scanpath_cnn_v1"


def render_scanpath(frame: pd.DataFrame, size: int = 256) -> np.ndarray:
    """Render one recording as a velocity-intensity scanpath image.

    Coordinates are normalized to its declared screen dimensions, vertically
    mirrored, and joined in chronological order.  No stimulus pixels are used.
    """
    rows = frame[frame.valid.astype(bool)].sort_values("timestamp_ms", kind="stable")
    canvas = np.zeros((size, size), dtype=np.float32)
    if len(rows) < 2:
        return canvas
    x = (rows.x.to_numpy(float) / rows.screen_width.to_numpy(float) * (size - 1)).clip(0, size - 1)
    y = ((1 - rows.y.to_numpy(float) / rows.screen_height.to_numpy(float)) * (size - 1)).clip(0, size - 1)
    times = rows.timestamp_ms.to_numpy(float)
    speed = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2) / np.maximum(np.diff(times), 1.0)
    scale = max(float(np.quantile(speed, 0.95)), 1e-6)
    intensity = 0.15 + 0.85 * np.clip(speed / scale, 0, 1)
    for index in range(len(speed)):
        _draw_line(canvas, x[index], y[index], x[index + 1], y[index + 1], intensity[index])
    return canvas


def _draw_line(canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float, value: float) -> None:
    points = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.rint(np.linspace(x0, x1, points)).astype(int)
    ys = np.rint(np.linspace(y0, y1, points)).astype(int)
    canvas[ys.clip(0, canvas.shape[0] - 1), xs.clip(0, canvas.shape[1] - 1)] = np.maximum(canvas[ys.clip(0, canvas.shape[0] - 1), xs.clip(0, canvas.shape[1] - 1)], value)


def scanpath_records(frame: pd.DataFrame, config) -> pd.DataFrame:
    required = {"participant_id", "recording_id", "experiment_id", "x", "y", "valid", "timestamp_ms", "screen_width", "screen_height"}
    if missing := required - set(frame.columns):
        raise ValueError(f"scanpath generation needs columns: {sorted(missing)}")
    records = []
    for (participant_id, recording_id, experiment_id), group in frame.groupby(["participant_id", "recording_id", "experiment_id"], sort=False):
        valid_count = int(group.valid.astype(bool).sum())
        if valid_count < config.min_valid_samples:
            continue
        record = {"participant_id": str(participant_id), "recording_id": str(recording_id), "experiment_id": str(experiment_id), "image": render_scanpath(group, config.jmir_image_size)}
        if "label" in group:
            labels = group.label.dropna().unique()
            if len(labels) != 1:
                raise ValueError("a scanpath recording has conflicting labels")
            record["label"] = str(labels[0])
        records.append(record)
    return pd.DataFrame(records)


def build_jmir_cnn():
    try:
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scanpath CNN support requires: pip install -e '.[cnn]'") from exc

    class JMIRScanpathCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 1))

        def forward(self, values):
            return self.head(self.features(values))
    return JMIRScanpathCNN()


class _TrainingScanpaths:
    """Lazy train-only augmentation avoids storing five full 256px copies."""
    def __init__(self, images, labels, weights, copies: int, seed: int) -> None:
        self.images, self.labels, self.weights = images, labels, weights
        self.copies, self.seed = copies, seed

    def __len__(self) -> int:
        return len(self.images) * (self.copies + 1)

    def __getitem__(self, index: int):
        import torch
        source_index, copy_index = index % len(self.images), index // len(self.images)
        image = self.images[source_index]
        if copy_index:
            generator = torch.Generator().manual_seed(self.seed + index)
            dx = int(torch.randint(-4, 5, (1,), generator=generator))
            dy = int(torch.randint(-4, 5, (1,), generator=generator))
            gain = float(torch.empty(1).uniform_(0.9, 1.1, generator=generator))
            image = torch.roll(image * gain, shifts=(dy, dx), dims=(1, 2)).clamp(0, 1)
        return image, self.labels[source_index], self.weights[source_index]


def _fit(train: pd.DataFrame, config, device: str, seed: int):
    import torch
    torch.manual_seed(seed)
    images = torch.tensor(np.stack(train.image.to_list())[:, None], dtype=torch.float32)
    labels = torch.tensor((train.label == config.positive_label).to_numpy(dtype=np.float32))
    weights = torch.tensor(1 / train.groupby("participant_id").participant_id.transform("size").to_numpy(dtype=np.float32))
    model = build_jmir_cnn().to(device); optimizer = torch.optim.Adam(model.parameters(), lr=config.jmir_learning_rate)
    loader = torch.utils.data.DataLoader(_TrainingScanpaths(images, labels, weights, config.jmir_augmentation_copies, seed), batch_size=config.jmir_batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(config.jmir_epochs):
        for values, targets, row_weights in loader:
            loss_values = torch.nn.functional.binary_cross_entropy_with_logits(model(values.to(device)).squeeze(1), targets.to(device), reduction="none")
            loss = (loss_values * row_weights.to(device)).sum() / row_weights.sum()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model


def _scores(model, records: pd.DataFrame, device: str) -> np.ndarray:
    import torch
    model.eval()
    images = torch.tensor(np.stack(records.image.to_list())[:, None], dtype=torch.float32).to(device)
    with torch.no_grad():
        return torch.sigmoid(model(images).squeeze(1)).cpu().numpy()


def evaluate_jmir_scanpath_cv(frame: pd.DataFrame, config, output: str | Path, folds: int = 4, device: str = "cpu") -> dict:
    from .classifier import _child_metrics, _stratified_child_folds
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    records = scanpath_records(frame, config)
    if records.empty or "label" not in records:
        raise ValueError("labelled scanpaths are required")
    children = records[["participant_id", "label"]].drop_duplicates()
    fold_sets = _stratified_child_folds(children, config, folds)
    all_scores = []
    for fold, test_ids in enumerate(fold_sets, start=1):
        train, test = records[~records.participant_id.isin(test_ids)], records[records.participant_id.isin(test_ids)].copy()
        model = _fit(train, config, device, config.seed + fold)
        test["recording_score"] = _scores(model, test, device); test["outer_fold"] = fold
        all_scores.append(test[["participant_id", "label", "recording_score", "outer_fold"]])
    oof = pd.concat(all_scores, ignore_index=True)
    child_scores = oof.groupby(["participant_id", "label"], as_index=False).recording_score.mean().rename(columns={"recording_score": "child_score"})
    metrics = _child_metrics((child_scores.label == config.positive_label).to_numpy(dtype=int), child_scores.child_score.to_numpy(dtype=float))
    metrics.update({"evaluation_unit": "participant", "outer_folds": folds, "n_children": int(len(child_scores)), "scanpath_records": int(len(records)), "image_size": config.jmir_image_size, "augmentation": {"copies_per_training_scanpath": config.jmir_augmentation_copies, "applied_before_split": False}})
    oof.to_csv(output / "oof_recording_scores.csv", index=False); child_scores.to_csv(output / "outer_fold_child_scores.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def train_jmir_scanpath_all(frame: pd.DataFrame, config, output: str | Path, device: str = "cpu") -> dict:
    import torch
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    records = scanpath_records(frame, config)
    if records.empty or "label" not in records:
        raise ValueError("labelled scanpaths are required")
    model = _fit(records, config, device, config.seed)
    torch.save({"state_dict": model.state_dict(), "config": asdict(config), "model_family": MODEL_FAMILY, "checkpoint_id": "jmir-scanpath-webcam-v1", "evaluation_status": "not_evaluated_all_data_retrain"}, output / "jmir_scanpath_cnn.pt")
    summary = {"purpose": "prospective/demo inference only; do not use for held-out evaluation", "children": int(records.participant_id.nunique()), "scanpath_records": int(len(records)), "architecture": "4x Conv2D+Pool, Dense(128), Dropout(0.4), Sigmoid", "augmentation": {"copies_per_training_scanpath": config.jmir_augmentation_copies, "train_only": True}}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def predict_jmir_scanpath(frame: pd.DataFrame, checkpoint_path: str | Path, device: str = "cpu"):
    import torch
    from .contracts import ClassifierResult
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("model_family") != MODEL_FAMILY:
        raise ValueError("checkpoint is not a JMIR scanpath CNN checkpoint")
    from .settings import TrainingConfig
    records = scanpath_records(frame, TrainingConfig(**checkpoint["config"]))
    if records.participant_id.nunique() != 1:
        raise ValueError("scanpath inference accepts samples for exactly one participant")
    if records.empty:
        return ClassifierResult("unavailable", [], None, 0, 0, checkpoint["checkpoint_id"], "insufficient valid gaze samples")
    model = build_jmir_cnn().to(device); model.load_state_dict(checkpoint["state_dict"])
    scores = _scores(model, records, device).tolist()
    return ClassifierResult("ok", scores, float(np.mean(scores)), len(scores), len(scores), checkpoint["checkpoint_id"])
