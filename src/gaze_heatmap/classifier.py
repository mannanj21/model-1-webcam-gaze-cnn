from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import ClassifierResult
from .maps import fixation_density_map, resize_mass_preserving
from .settings import TrainingConfig


class L2LogisticRegression:
    """Small deterministic logistic baseline with train-fold standardization."""

    def __init__(self, l2: float = 0.01, learning_rate: float = 0.05, iterations: int = 2_000) -> None:
        self.l2, self.learning_rate, self.iterations = l2, learning_rate, iterations

    def fit(self, features: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray) -> "L2LogisticRegression":
        self.mean_ = features.mean(axis=0)
        self.scale_ = features.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        values = (features - self.mean_) / self.scale_
        self.coef_ = np.zeros(values.shape[1], dtype=float)
        self.intercept_ = 0.0
        sample_weight = sample_weight / sample_weight.sum()
        for _ in range(self.iterations):
            logits = np.clip(values @ self.coef_ + self.intercept_, -35, 35)
            probabilities = 1 / (1 + np.exp(-logits))
            residual = (probabilities - labels) * sample_weight
            self.coef_ -= self.learning_rate * (values.T @ residual + self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * residual.sum()
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        values = (features - self.mean_) / self.scale_
        logits = np.clip(values @ self.coef_ + self.intercept_, -35, 35)
        positive = 1 / (1 + np.exp(-logits))
        return np.column_stack((1 - positive, positive))


def recording_features(frame: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    required = {"participant_id", "recording_id", "experiment_id", "x", "y"}
    if missing := required - set(frame.columns):
        raise ValueError(f"missing required columns: {sorted(missing)}")
    rows: list[dict] = []
    for key, samples in frame.groupby(["participant_id", "recording_id", "experiment_id"], sort=True):
        raw_samples = samples
        attempted_samples = len(raw_samples)
        width = _dimension(raw_samples, "screen_width")
        height = _dimension(raw_samples, "screen_height")
        labels = raw_samples.label.dropna().unique() if "label" in raw_samples else []
        if "label" in raw_samples and len(labels) != 1:
            raise ValueError(f"recording {key} has conflicting labels")
        if "valid" in samples:
            samples = samples[samples.valid.fillna(False).astype(bool)]
        density = fixation_density_map(samples.x.to_numpy(), samples.y.to_numpy(), width, height, config.grid_size, config.gaussian_sigma)
        row = {
            "participant_id": key[0], "recording_id": key[1], "experiment_id": key[2],
            "valid_samples": density.valid_samples, "attempted_samples": attempted_samples,
            "usable": density.valid_samples >= config.min_valid_samples,
            "features": resize_mass_preserving(density.grid, config.baseline_grid_size).ravel(),
            "map_64": density.grid,
        }
        if "label" in raw_samples:
            row["label"] = str(labels[0])
        rows.append(row)
    return pd.DataFrame(rows)


def train_baseline(frame: pd.DataFrame, config: TrainingConfig, output: str | Path) -> dict:
    import joblib

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features = recording_features(frame, config)
    usable = features[features.usable].copy()
    valid_labels = {config.positive_label, config.negative_label}
    if set(usable.label.unique()) - valid_labels or set(usable.label.unique()) != valid_labels:
        raise ValueError(f"usable data must contain exactly labels {sorted(valid_labels)}")
    child_labels = usable.groupby("participant_id").label.nunique()
    if (child_labels > 1).any():
        raise ValueError("a participant has conflicting labels")
    child_table = usable.drop_duplicates("participant_id").sort_values("participant_id")
    if child_table.shape[0] < 4 or child_table.label.value_counts().min() < 2:
        raise ValueError("need at least two children in each class for a held-out grouped split")
    train_children, test_children = _stratified_child_holdout(child_table, config)
    if train_children & test_children:
        raise AssertionError("participant leakage in split")
    train = usable[usable.participant_id.isin(train_children)].copy()
    test = usable[usable.participant_id.isin(test_children)].copy()
    x_train, y_train = _matrix(train), _labels(train, config)
    x_test, y_test = _matrix(test), _labels(test, config)
    # Every participant contributes a total training weight of one.
    sample_weight = 1 / train.groupby("participant_id").participant_id.transform("size").to_numpy()
    model = L2LogisticRegression()
    model.fit(x_train, y_train, sample_weight=sample_weight)
    test["recording_score"] = model.predict_proba(x_test)[:, 1]
    child_scores = test.groupby(["participant_id", "label"], as_index=False).recording_score.mean()
    y_child = _labels(child_scores, config)
    p_child = child_scores.recording_score.to_numpy()
    threshold = 0.5
    pred_child = (p_child >= threshold).astype(int)
    tn = int(((y_child == 0) & (pred_child == 0)).sum())
    fp = int(((y_child == 0) & (pred_child == 1)).sum())
    fn = int(((y_child == 1) & (pred_child == 0)).sum())
    tp = int(((y_child == 1) & (pred_child == 1)).sum())
    sensitivity = float(tp / (tp + fn)) if tp + fn else None
    specificity = float(tn / (tn + fp)) if tn + fp else None
    metrics = {
        "n_train_children": len(train_children), "n_test_children": len(test_children),
        "roc_auc": _roc_auc(y_child, p_child),
        "balanced_accuracy": None if sensitivity is None or specificity is None else (sensitivity + specificity) / 2,
        "sensitivity": sensitivity, "specificity": specificity,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]], "threshold": threshold,
        "majority_class_balanced_accuracy": 0.5,
        "coverage_by_label": _coverage_by_label(features),
    }
    bundle = {"model": model, "config": asdict(config), "checkpoint_id": "baseline-logreg-numpy-v1"}
    joblib.dump(bundle, output / "model.joblib")
    child_scores.to_csv(output / "held_out_child_scores.csv", index=False)
    features.drop(columns=["features", "map_64"]).to_csv(output / "recording_coverage.csv", index=False)
    (output / "splits.json").write_text(json.dumps({"train_participants": sorted(train_children), "test_participants": sorted(test_children)}, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def predict_recordings(frame: pd.DataFrame, model_path: str | Path) -> ClassifierResult:
    import joblib

    bundle = joblib.load(model_path)
    config = TrainingConfig(**bundle["config"])
    records = recording_features(frame, config)
    if records.participant_id.nunique() != 1:
        raise ValueError("classifier inference accepts recordings for exactly one participant at a time")
    usable = records[records.usable]
    if usable.empty:
        return ClassifierResult("unavailable", [], None, 0, len(records), bundle["checkpoint_id"], "insufficient valid gaze samples")
    scores = bundle["model"].predict_proba(_matrix(usable))[:, 1].tolist()
    return ClassifierResult("ok", scores, float(np.mean(scores)), len(scores), len(records), bundle["checkpoint_id"])


def evaluate_baseline_cv(frame: pd.DataFrame, config: TrainingConfig, output: str | Path, folds: int = 4) -> dict:
    """Evaluate L2 logistic regression in participant-disjoint outer folds."""
    import joblib

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features = recording_features(frame, config)
    usable = features[features.usable].copy()
    children = _child_table(usable, config)
    fold_sets = _stratified_child_folds(children, config, folds)
    oof: list[pd.DataFrame] = []
    split_manifest: dict[str, dict] = {}
    for fold, test_children in enumerate(fold_sets, start=1):
        train_children = set(children.participant_id.astype(str)) - test_children
        train = usable[usable.participant_id.isin(train_children)]
        test = usable[usable.participant_id.isin(test_children)].copy()
        weights = 1 / train.groupby("participant_id").participant_id.transform("size").to_numpy()
        model = L2LogisticRegression().fit(_matrix(train), _labels(train, config), weights)
        test["recording_score"] = model.predict_proba(_matrix(test))[:, 1]
        child_scores = test.groupby(["participant_id", "label"], as_index=False).recording_score.mean()
        child_scores["fold"] = fold
        oof.append(child_scores)
        joblib.dump({"model": model, "config": asdict(config), "checkpoint_id": f"baseline-logreg-numpy-cv-fold-{fold}"}, output / f"fold_{fold}.joblib")
        split_manifest[str(fold)] = {"train_participants": sorted(train_children), "test_participants": sorted(test_children)}
    all_scores = pd.concat(oof, ignore_index=True)
    metrics = _child_metrics(_labels(all_scores, config), all_scores.recording_score.to_numpy())
    metrics.update({"outer_folds": folds, "n_children": int(len(all_scores)), "coverage_by_label": _coverage_by_label(features)})
    all_scores.to_csv(output / "outer_fold_child_scores.csv", index=False)
    (output / "outer_splits.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _dimension(samples: pd.DataFrame, column: str) -> float:
    if column not in samples:
        raise ValueError(f"{column} is required to interpret stimulus-pixel coordinates")
    values = samples[column].dropna().unique()
    if len(values) != 1 or float(values[0]) <= 0:
        raise ValueError(f"each recording requires one positive {column}")
    return float(values[0])


def _matrix(records: pd.DataFrame) -> np.ndarray:
    return np.stack(records.features.to_list())


def _labels(records: pd.DataFrame, config: TrainingConfig) -> np.ndarray:
    return (records.label.to_numpy() == config.positive_label).astype(int)


def _stratified_child_holdout(child_table: pd.DataFrame, config: TrainingConfig) -> tuple[set[str], set[str]]:
    rng = np.random.default_rng(config.seed)
    train, test = set(), set()
    for label in (config.negative_label, config.positive_label):
        identifiers = child_table.loc[child_table.label == label, "participant_id"].astype(str).to_numpy()
        if len(identifiers) < 2:
            raise ValueError("need at least two children in each class for a held-out grouped split")
        rng.shuffle(identifiers)
        test_count = max(1, round(len(identifiers) * 0.25))
        test.update(identifiers[:test_count].tolist())
        train.update(identifiers[test_count:].tolist())
    return train, test


def _child_table(records: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    children = records.drop_duplicates("participant_id")[["participant_id", "label"]].copy()
    if set(children.label) != {config.positive_label, config.negative_label}:
        raise ValueError("usable data must contain both configured classes")
    if records.groupby("participant_id").label.nunique().gt(1).any():
        raise ValueError("a participant has conflicting labels")
    return children.sort_values("participant_id")


def _stratified_child_folds(child_table: pd.DataFrame, config: TrainingConfig, folds: int) -> list[set[str]]:
    if folds < 2:
        raise ValueError("outer folds must be at least two")
    rng = np.random.default_rng(config.seed)
    result = [set() for _ in range(folds)]
    for label in (config.negative_label, config.positive_label):
        identifiers = child_table.loc[child_table.label == label, "participant_id"].astype(str).to_numpy()
        if len(identifiers) < folds:
            raise ValueError(f"class {label} has fewer children than requested folds")
        rng.shuffle(identifiers)
        for index, participant in enumerate(identifiers):
            result[index % folds].add(participant)
    return result


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives, negatives = scores[labels == 1], scores[labels == 0]
    if not len(positives) or not len(negatives):
        return None
    return float((positives[:, None] > negatives[None, :]).mean() + 0.5 * (positives[:, None] == negatives[None, :]).mean())


def _child_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    predicted = (scores >= 0.5).astype(int)
    tn = int(((labels == 0) & (predicted == 0)).sum())
    fp = int(((labels == 0) & (predicted == 1)).sum())
    fn = int(((labels == 1) & (predicted == 0)).sum())
    tp = int(((labels == 1) & (predicted == 1)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "roc_auc": _roc_auc(labels, scores), "balanced_accuracy": None if sensitivity is None or specificity is None else (sensitivity + specificity) / 2,
        "sensitivity": sensitivity, "specificity": specificity, "confusion_matrix": [[tn, fp], [fn, tp]], "threshold": 0.5,
    }


def _coverage_by_label(records: pd.DataFrame) -> dict:
    child_counts = records[records.usable].groupby(["label", "participant_id"]).size().groupby("label")
    return {
        str(label): {"children": int(len(counts)), "min_usable_recordings": int(counts.min()), "max_usable_recordings": int(counts.max()), "mean_usable_recordings": float(counts.mean())}
        for label, counts in child_counts
    }
