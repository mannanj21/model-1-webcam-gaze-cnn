"""CARS-free, webcam-compatible adaptation of the Frontiers CNN-LSTM.

This is intentionally separate from the heatmap CNN.  It operates on a common
per-sample feature table that can be constructed from either the Cilia export
or a calibrated webcam session.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = (
    "gaze_x", "gaze_y", "delta_x", "delta_y", "speed", "time_fraction",
    "tracking_ratio", "trial_code", "stimulus_code", "category_code",
)
MODEL_FAMILY = "frontiers_webcam_cnn_lstm_v1"


def build_frontiers_cnn_lstm(feature_count: int = len(FEATURE_COLUMNS)):
    """Published CNN-LSTM shape: Conv1D(64) -> pool(1) -> LSTM(64) -> MLP."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("CNN-LSTM support requires: pip install -e '.[cnn]'") from exc

    class FrontiersWebcamCNNLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Keras-style input shape (1, k): one time step with k feature
            # channels.  This is deliberately *not* a sequence of k steps.
            self.conv = nn.Conv1d(feature_count, 64, kernel_size=3, padding="same")
            self.pool = nn.MaxPool1d(kernel_size=1)
            self.lstm = nn.LSTM(input_size=64, hidden_size=64, batch_first=True)
            self.dropout_after_lstm = nn.Dropout(0.4)
            self.dense = nn.Linear(64, 32)
            self.dropout_after_dense = nn.Dropout(0.4)
            self.output = nn.Linear(32, 1)

        def forward(self, batch):
            # batch is (N, 1, k); Conv1D expects (N, channels, length).
            values = self.pool(torch.relu(self.conv(batch.transpose(1, 2)))).transpose(1, 2)
            values, _ = self.lstm(values)
            values = self.dropout_after_lstm(values[:, -1, :])
            values = self.dropout_after_dense(torch.relu(self.dense(values)))
            return self.output(values)

    return FrontiersWebcamCNNLSTM()


def frontiers_feature_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn canonical gaze samples into the fixed, webcam-reproducible schema."""
    required = {"participant_id", "recording_id", "timestamp_ms", "screen_width", "screen_height", "x", "y", "valid"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"frontiers feature extraction needs columns: {sorted(missing)}")
    source = frame.copy()
    source["valid"] = source.valid.astype(bool)
    source = source[source.valid].copy()
    if source.empty:
        return pd.DataFrame(columns=["participant_id", "recording_id", "label", *FEATURE_COLUMNS])
    source["participant_id"] = source.participant_id.astype(str)
    source["recording_id"] = source.recording_id.astype(str)
    source = source.sort_values(["participant_id", "recording_id", "timestamp_ms"], kind="stable")
    source["gaze_x"] = source.x.astype(float) / source.screen_width.astype(float)
    source["gaze_y"] = source.y.astype(float) / source.screen_height.astype(float)
    grouped = source.groupby(["participant_id", "recording_id"], sort=False)
    source["delta_x"] = grouped.gaze_x.diff().fillna(0.0)
    source["delta_y"] = grouped.gaze_y.diff().fillna(0.0)
    elapsed = grouped.timestamp_ms.transform(lambda series: series - series.iloc[0]).astype(float)
    duration = grouped.timestamp_ms.transform(lambda series: max(float(series.iloc[-1] - series.iloc[0]), 1.0))
    source["time_fraction"] = elapsed / duration
    dt = grouped.timestamp_ms.diff().fillna(1.0).clip(lower=1.0).astype(float) / 1000.0
    source["speed"] = np.sqrt(source.delta_x ** 2 + source.delta_y ** 2) / dt
    attempted = frame.assign(participant_id=frame.participant_id.astype(str), recording_id=frame.recording_id.astype(str)).groupby(["participant_id", "recording_id"], sort=False).valid.agg(["count", "sum"])
    source = source.join((attempted["sum"] / attempted["count"]).rename("tracking_ratio"), on=["participant_id", "recording_id"])
    source["trial_code"] = source.recording_id.map(_protocol_code).astype(float)
    source["stimulus_code"] = source.trial_code
    source["category_code"] = source.trial_code.map(_category_code).astype(float)
    # Conservative bounds avoid a handful of tracking jumps dominating training.
    source["speed"] = source.speed.clip(upper=float(source.speed.quantile(0.99)))
    keep = ["participant_id", "recording_id", *FEATURE_COLUMNS]
    if "label" in source:
        keep.insert(2, "label")
    return source[keep].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def _protocol_code(recording_id: str) -> int:
    import re
    match = re.search(r"Trial(\d+)", recording_id)
    return int(match.group(1)) - 2 if match else 0


def _category_code(trial: float) -> int:
    # Fixed, label-independent groups based on the original Session 6 ordering.
    trial = int(trial)
    if trial in (0, 1, 7, 8, 15, 16):
        return 0  # attention/face-forward style
    if trial in (2, 3, 4, 5, 6):
        return 1  # dog/social-cue sequence
    if trial in (9, 10, 11, 12, 13, 14):
        return 2  # cat/social-cue sequence
    return 3


def _standardize(train: pd.DataFrame, other: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    train_values = train.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    other_values = other.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return (train_values - mean) / scale, (other_values - mean) / scale, {"mean": mean.tolist(), "scale": scale.tolist(), "columns": list(FEATURE_COLUMNS)}


def _fit(train: pd.DataFrame, validation: pd.DataFrame, config, device: str, seed: int):
    import torch

    torch.manual_seed(seed)
    x_train, x_validation, scaler = _standardize(train, validation)
    labels = (train.label == config.positive_label).to_numpy(dtype=np.float32)
    weights = 1 / train.groupby("participant_id").participant_id.transform("size").to_numpy(dtype=np.float32)
    model = build_frontiers_cnn_lstm().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.frontiers_learning_rate)
    data = torch.utils.data.TensorDataset(torch.tensor(x_train[:, None], dtype=torch.float32), torch.tensor(labels), torch.tensor(weights))
    loader = torch.utils.data.DataLoader(data, batch_size=config.frontiers_batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best_state, best_loss, stale, used_epochs = None, float("inf"), 0, 0
    x_validation_tensor = torch.tensor(x_validation[:, None], dtype=torch.float32).to(device)
    y_validation = torch.tensor((validation.label == config.positive_label).to_numpy(dtype=np.float32)).to(device)
    for epoch in range(config.frontiers_epochs):
        model.train()
        for values, targets, row_weights in loader:
            logits = model(values.to(device)).squeeze(1)
            losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.to(device), reduction="none")
            loss = (losses * row_weights.to(device)).sum() / row_weights.sum()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(torch.nn.functional.binary_cross_entropy_with_logits(model(x_validation_tensor).squeeze(1), y_validation).item())
        used_epochs = epoch + 1
        if validation_loss < best_loss - 1e-6:
            best_loss, stale = validation_loss, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.frontiers_early_stopping_patience:
                break
    model.load_state_dict(best_state)
    return model, scaler, {"epochs_used": used_epochs, "best_validation_loss": best_loss}


def _participant_validation_split(train: pd.DataFrame, config, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    validation_ids: list[str] = []
    for _, group in train[["participant_id", "label"]].drop_duplicates().groupby("label"):
        ids = group.participant_id.to_numpy().copy(); rng.shuffle(ids)
        validation_ids.extend(ids[:max(1, round(len(ids) * 0.2))])
    validation = train[train.participant_id.isin(validation_ids)].copy()
    fitted = train[~train.participant_id.isin(validation_ids)].copy()
    if fitted.empty or validation.empty:
        raise ValueError("not enough participant groups for CNN-LSTM validation")
    return fitted, validation


def _scores(model, rows: pd.DataFrame, scaler: dict, device: str) -> np.ndarray:
    import torch

    values = rows.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    values = (values - np.asarray(scaler["mean"], dtype=np.float32)) / np.asarray(scaler["scale"], dtype=np.float32)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(values[:, None], dtype=torch.float32).to(device)).squeeze(1)).cpu().numpy()


def _frontiers_coverage_by_label(frame: pd.DataFrame) -> dict:
    """Coverage report for raw canonical samples, without heatmap assumptions."""
    usable = frontiers_feature_rows(frame)
    if usable.empty or "label" not in usable:
        return {}
    recordings = usable.groupby(["label", "participant_id"]).recording_id.nunique()
    result = {}
    for label, values in recordings.groupby(level=0):
        counts = values.to_numpy(dtype=int)
        result[str(label)] = {
            "children": int(len(counts)),
            "min_feature_recordings": int(counts.min()),
            "max_feature_recordings": int(counts.max()),
            "mean_feature_recordings": float(counts.mean()),
        }
    return result


def evaluate_frontiers_cnn_lstm_cv(frame: pd.DataFrame, config, output: str | Path, folds: int = 4, device: str = "cpu") -> dict:
    from .classifier import _child_metrics, _stratified_child_folds

    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = frontiers_feature_rows(frame)
    if "label" not in rows or rows.empty:
        raise ValueError("labelled usable gaze samples are required")
    children = rows[["participant_id", "label"]].drop_duplicates()
    fold_sets = _stratified_child_folds(children, config, folds)
    collected = []
    for fold, test_ids in enumerate(fold_sets, start=1):
        outer_train, outer_test = rows[~rows.participant_id.isin(test_ids)], rows[rows.participant_id.isin(test_ids)]
        fitted, validation = _participant_validation_split(outer_train, config, config.seed + fold)
        model, scaler, details = _fit(fitted, validation, config, device, config.seed + fold)
        outer_test = outer_test.copy(); outer_test["row_score"] = _scores(model, outer_test, scaler, device); outer_test["outer_fold"] = fold
        collected.append(outer_test[["participant_id", "label", "row_score", "outer_fold"]])
    oof_rows = pd.concat(collected, ignore_index=True)
    child_scores = oof_rows.groupby(["participant_id", "label"], as_index=False).row_score.mean().rename(columns={"row_score": "child_score"})
    metrics = _child_metrics(
        (child_scores.label == config.positive_label).to_numpy(dtype=int),
        child_scores.child_score.to_numpy(dtype=float),
    )
    metrics.update({"evaluation_unit": "participant", "outer_folds": folds, "n_children": int(len(child_scores)), "feature_columns": list(FEATURE_COLUMNS), "excluded_features": ["CARS_Score", "left/right point of regard", "left/right gaze vectors", "tracker categories"], "coverage_by_label": _frontiers_coverage_by_label(frame)})
    oof_rows.to_csv(output / "oof_row_scores.csv", index=False)
    child_scores.to_csv(output / "outer_fold_child_scores.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def train_frontiers_cnn_lstm_all(frame: pd.DataFrame, config, output: str | Path, device: str = "cpu") -> dict:
    import torch

    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = frontiers_feature_rows(frame)
    if "label" not in rows or rows.empty:
        raise ValueError("labelled usable gaze samples are required")
    fitted, validation = _participant_validation_split(rows, config, config.seed)
    model, scaler, fit_details = _fit(fitted, validation, config, device, config.seed)
    checkpoint = {"state_dict": model.state_dict(), "config": asdict(config), "model_family": MODEL_FAMILY, "feature_columns": list(FEATURE_COLUMNS), "scaler": scaler, "checkpoint_id": "frontiers-webcam-cars-free-v1", "training": fit_details, "evaluation_status": "not_evaluated_all_data_retrain"}
    torch.save(checkpoint, output / "frontiers_webcam_cnn_lstm.pt")
    summary = {"purpose": "prospective/demo inference only; do not use this checkpoint for held-out evaluation", "children": int(rows.participant_id.nunique()), "samples": int(len(rows)), "architecture": "Conv1D(64)-MaxPool1D(1)-LSTM(64)-Dropout(0.4)-Dense(32)-Dropout(0.4)-Sigmoid", "feature_columns": list(FEATURE_COLUMNS), "training": fit_details, "coverage_by_label": _frontiers_coverage_by_label(frame)}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def predict_frontiers_cnn_lstm(frame: pd.DataFrame, checkpoint_path: str | Path, device: str = "cpu"):
    import torch
    from .contracts import ClassifierResult

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("model_family") != MODEL_FAMILY:
        raise ValueError("checkpoint is not a Frontiers webcam CNN-LSTM checkpoint")
    rows = frontiers_feature_rows(frame)
    if rows.participant_id.nunique() != 1:
        raise ValueError("CNN-LSTM inference accepts samples for exactly one participant")
    if rows.empty:
        return ClassifierResult("unavailable", [], None, 0, 0, checkpoint["checkpoint_id"], "insufficient valid gaze samples")
    model = build_frontiers_cnn_lstm().to(device); model.load_state_dict(checkpoint["state_dict"])
    row_scores = _scores(model, rows, checkpoint["scaler"], device).tolist()
    return ClassifierResult("ok", row_scores, float(np.mean(row_scores)), int(rows.recording_id.nunique()), int(rows.recording_id.nunique()), checkpoint["checkpoint_id"])
