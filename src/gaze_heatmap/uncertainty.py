from __future__ import annotations

import numpy as np
import pandas as pd

from .classifier import _child_metrics


def stratified_bootstrap_intervals(
    scores: pd.DataFrame,
    positive_label: str = "ASD",
    replicates: int = 2_000,
    seed: int = 2026,
) -> dict:
    """Percentile intervals by resampling children independently within class."""
    required = {"participant_id", "label", "recording_score"}
    if missing := required - set(scores.columns):
        raise ValueError(f"missing out-of-fold columns: {sorted(missing)}")
    if scores.participant_id.duplicated().any():
        raise ValueError("out-of-fold input must have one row per child")
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    positive = scores[scores.label == positive_label]
    negative = scores[scores.label != positive_label]
    if positive.empty or negative.empty:
        raise ValueError("both classes are required")
    rng = np.random.default_rng(seed)
    metrics = {"roc_auc": [], "balanced_accuracy": [], "sensitivity": [], "specificity": []}
    positive_scores = positive.recording_score.to_numpy()
    negative_scores = negative.recording_score.to_numpy()
    for _ in range(replicates):
        sampled_positive = rng.choice(positive_scores, len(positive_scores), replace=True)
        sampled_negative = rng.choice(negative_scores, len(negative_scores), replace=True)
        labels = np.concatenate((np.ones(len(sampled_positive), dtype=int), np.zeros(len(sampled_negative), dtype=int)))
        values = np.concatenate((sampled_positive, sampled_negative))
        report = _child_metrics(labels, values)
        for key in metrics:
            metrics[key].append(report[key])
    return {
        "method": "stratified nonparametric child-level bootstrap percentile interval",
        "replicates": replicates,
        "seed": seed,
        "children": {"positive": int(len(positive)), "negative": int(len(negative))},
        "intervals_95": {
            key: {"lower": float(np.quantile(values, 0.025)), "upper": float(np.quantile(values, 0.975))}
            for key, values in metrics.items()
        },
    }
