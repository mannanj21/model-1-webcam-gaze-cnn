"""Optional PyTorch CNN baseline specified in the implementation plan."""

from __future__ import annotations

import pandas as pd


def build_cnn(architecture: str = "legacy"):
    """Return the 64×64 grayscale classifier; import torch only when requested."""
    try:
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("CNN support requires the optional dependency: pip install -e '.[cnn]'") from exc

    class LegacyGazeCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(1024, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
            )

        def forward(self, batch):
            return self.head(self.features(batch))

    class CompactGazeCNN(nn.Module):
        """Lower-capacity, GroupNorm-regularized candidate for the 24-child cohort."""
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.GroupNorm(4, 8), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, 1))

        def forward(self, batch):
            return self.head(self.features(batch))

    if architecture == "legacy":
        return LegacyGazeCNN()
    if architecture == "compact":
        return CompactGazeCNN()
    raise ValueError("architecture must be 'legacy' or 'compact'")


def train_cnn_baseline(frame, config, output, device: str = "cpu") -> dict:
    """Train the fixed CNN on a participant-disjoint holdout split.

    This deliberately uses a fixed epoch count rather than choosing from the
    test split. For small datasets, tune only with a further train-child split.
    """
    import json
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("CNN support requires the optional dependency: pip install -e '.[cnn]'") from exc
    from .classifier import _labels, recording_features

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = recording_features(frame, config)
    records = records[records.usable].copy()
    train_ids, test_ids = _stratified_child_holdout(records, config)
    train = records[records.participant_id.isin(train_ids)].copy()
    test = records[records.participant_id.isin(test_ids)].copy()
    torch.manual_seed(config.seed)
    model = build_cnn(config.cnn_architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.cnn_learning_rate)
    x_train = torch.tensor(np.stack(train.map_64.to_list())[:, None, :, :], dtype=torch.float32)
    y_train = torch.tensor(_labels(train, config), dtype=torch.float32)
    weights = torch.tensor(1 / train.groupby("participant_id").participant_id.transform("size").to_numpy(), dtype=torch.float32)
    generator = torch.Generator().manual_seed(config.seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train, weights), batch_size=config.cnn_batch_size, shuffle=True, generator=generator)
    model.train()
    for _ in range(config.cnn_epochs):
        for maps, labels, row_weights in loader:
            logits = model(maps.to(device)).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.to(device), reduction="none")
            loss = (loss * row_weights.to(device)).sum() / row_weights.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    x_test = torch.tensor(np.stack(test.map_64.to_list())[:, None, :, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        scores = torch.sigmoid(model(x_test).squeeze(1)).cpu().numpy()
    test["recording_score"] = scores
    child_scores = test.groupby(["participant_id", "label"], as_index=False).recording_score.mean()
    metrics = _child_metrics(_labels(child_scores, config), child_scores.recording_score.to_numpy())
    payload = {"state_dict": model.state_dict(), "config": asdict(config), "architecture": config.cnn_architecture, "checkpoint_id": "cnn-v1", "device": device}
    torch.save(payload, output / "cnn.pt")
    child_scores.to_csv(output / "held_out_child_scores.csv", index=False)
    records.drop(columns=["features", "map_64"]).to_csv(output / "recording_coverage.csv", index=False)
    (output / "splits.json").write_text(json.dumps({"train_participants": sorted(train_ids), "test_participants": sorted(test_ids)}, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def predict_cnn_recordings(frame, checkpoint_path, device: str = "cpu"):
    """Reload a CNN checkpoint and score recordings for one participant."""
    import numpy as np
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("CNN support requires the optional dependency: pip install -e '.[cnn]'") from exc
    from .classifier import recording_features
    from .contracts import ClassifierResult
    from .settings import TrainingConfig

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    records = recording_features(frame, config)
    if records.participant_id.nunique() != 1:
        raise ValueError("CNN inference accepts recordings for exactly one participant at a time")
    usable = records[records.usable]
    if usable.empty:
        return ClassifierResult("unavailable", [], None, 0, len(records), checkpoint["checkpoint_id"], "insufficient valid gaze samples")
    model = build_cnn(checkpoint.get("architecture", "legacy")).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    maps = np.stack(usable.map_64.to_list())[:, None, :, :]
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.tensor(maps, dtype=torch.float32).to(device)).squeeze(1)).cpu().numpy().tolist()
    return ClassifierResult("ok", scores, float(np.mean(scores)), len(scores), len(records), checkpoint["checkpoint_id"])


def evaluate_cnn_cv(frame, config, output, folds: int = 4, device: str = "cpu") -> dict:
    """Evaluate the fixed CNN using the same participant outer folds as baseline CV."""
    import json
    from pathlib import Path

    import numpy as np
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("CNN support requires PyTorch") from exc
    from .classifier import _child_metrics, _child_table, _coverage_by_label, _labels, _stratified_child_folds, recording_features

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = recording_features(frame, config)
    usable = records[records.usable].copy()
    children = _child_table(usable, config)
    fold_sets = _stratified_child_folds(children, config, folds)
    oof, manifest = [], {}
    for fold, test_children in enumerate(fold_sets, start=1):
        train_children = set(children.participant_id.astype(str)) - test_children
        train, test = usable[usable.participant_id.isin(train_children)].copy(), usable[usable.participant_id.isin(test_children)].copy()
        torch.manual_seed(config.seed + fold)
        model = build_cnn(config.cnn_architecture).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.cnn_learning_rate)
        x_train = torch.tensor(np.stack(train.map_64.to_list())[:, None], dtype=torch.float32)
        y_train = torch.tensor(_labels(train, config), dtype=torch.float32)
        weights = torch.tensor(1 / train.groupby("participant_id").participant_id.transform("size").to_numpy(), dtype=torch.float32)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train, weights), batch_size=config.cnn_batch_size, shuffle=True, generator=torch.Generator().manual_seed(config.seed + fold))
        model.train()
        for _ in range(config.cnn_epochs):
            for maps, labels, row_weights in loader:
                logits = model(maps.to(device)).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.to(device), reduction="none")
                loss = (loss * row_weights.to(device)).sum() / row_weights.sum()
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(torch.tensor(np.stack(test.map_64.to_list())[:, None], dtype=torch.float32).to(device)).squeeze(1)).cpu().numpy()
        test["recording_score"] = scores
        child_scores = test.groupby(["participant_id", "label"], as_index=False).recording_score.mean()
        child_scores["fold"] = fold
        oof.append(child_scores)
        torch.save({"state_dict": model.state_dict(), "config": __import__('dataclasses').asdict(config), "architecture": config.cnn_architecture, "checkpoint_id": f"cnn-cv-fold-{fold}", "device": device}, output / f"fold_{fold}.pt")
        manifest[str(fold)] = {"train_participants": sorted(train_children), "test_participants": sorted(test_children)}
    all_scores = pd.concat(oof, ignore_index=True)
    metrics = _child_metrics(_labels(all_scores, config), all_scores.recording_score.to_numpy())
    metrics.update({"outer_folds": folds, "n_children": int(len(all_scores)), "coverage_by_label": _coverage_by_label(records)})
    all_scores.to_csv(output / "outer_fold_child_scores.csv", index=False)
    (output / "outer_splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def select_cnn_architecture_nested_cv(frame, config, output, folds: int = 4, device: str = "cpu") -> dict:
    """Nested child-disjoint selection between fixed CNN candidates.

    Architecture selection uses only each outer-training cohort.  The outer
    fold is never used to choose the candidate, avoiding selection leakage.
    """
    import json
    from pathlib import Path

    import numpy as np
    from .classifier import _child_metrics, _child_table, _coverage_by_label, _labels, _stratified_child_folds, recording_features

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = recording_features(frame, config)
    usable = records[records.usable].copy()
    children = _child_table(usable, config)
    outer_sets = _stratified_child_folds(children, config, folds)
    candidates = ("legacy", "compact")
    all_scores, manifest = [], {}
    for outer_fold, outer_test_ids in enumerate(outer_sets, start=1):
        outer_train_ids = set(children.participant_id.astype(str)) - outer_test_ids
        outer_train = usable[usable.participant_id.isin(outer_train_ids)].copy()
        inner_children = _child_table(outer_train, config)
        inner_sets = _stratified_child_folds(inner_children, config, 3)
        candidate_scores: dict[str, list[float]] = {candidate: [] for candidate in candidates}
        for candidate in candidates:
            for inner_fold, inner_test_ids in enumerate(inner_sets, start=1):
                inner_train = outer_train[~outer_train.participant_id.isin(inner_test_ids)].copy()
                inner_test = outer_train[outer_train.participant_id.isin(inner_test_ids)].copy()
                model = _fit_cnn(inner_train, config, candidate, device, config.seed + outer_fold * 100 + inner_fold)
                inner_test["recording_score"] = _cnn_scores(model, inner_test, device)
                child_scores = inner_test.groupby(["participant_id", "label"], as_index=False).recording_score.mean()
                metric = _child_metrics(_labels(child_scores, config), child_scores.recording_score.to_numpy())["balanced_accuracy"]
                if metric is not None:
                    candidate_scores[candidate].append(float(metric))
        means = {candidate: float(np.mean(values)) if values else float("-inf") for candidate, values in candidate_scores.items()}
        selected = max(candidates, key=lambda candidate: (means[candidate], candidate == "compact"))
        final_model = _fit_cnn(outer_train, config, selected, device, config.seed + outer_fold)
        outer_test = usable[usable.participant_id.isin(outer_test_ids)].copy()
        outer_test["recording_score"] = _cnn_scores(final_model, outer_test, device)
        child_scores = outer_test.groupby(["participant_id", "label"], as_index=False).recording_score.mean()
        child_scores["fold"] = outer_fold
        child_scores["selected_architecture"] = selected
        all_scores.append(child_scores)
        torch = __import__("torch")
        torch.save({"state_dict": final_model.state_dict(), "config": __import__("dataclasses").asdict(config), "architecture": selected, "checkpoint_id": f"cnn-nested-fold-{outer_fold}", "device": device}, output / f"fold_{outer_fold}.pt")
        manifest[str(outer_fold)] = {"train_participants": sorted(outer_train_ids), "test_participants": sorted(outer_test_ids), "inner_balanced_accuracy": means, "selected_architecture": selected}
    result_scores = pd.concat(all_scores, ignore_index=True)
    metrics = _child_metrics(_labels(result_scores, config), result_scores.recording_score.to_numpy())
    metrics.update({"outer_folds": folds, "n_children": int(len(result_scores)), "coverage_by_label": _coverage_by_label(records), "selection_protocol": "nested child-disjoint inner CV; selected by mean inner balanced accuracy"})
    result_scores.to_csv(output / "outer_fold_child_scores.csv", index=False)
    (output / "architecture_selection.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def _fit_cnn(train, config, architecture: str, device: str, seed: int):
    import numpy as np
    import torch
    from .classifier import _labels

    torch.manual_seed(seed)
    model = build_cnn(architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.cnn_learning_rate)
    maps = torch.tensor(np.stack(train.map_64.to_list())[:, None], dtype=torch.float32)
    labels = torch.tensor(_labels(train, config), dtype=torch.float32)
    weights = torch.tensor(1 / train.groupby("participant_id").participant_id.transform("size").to_numpy(), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(maps, labels, weights), batch_size=config.cnn_batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(config.cnn_epochs):
        for batch_maps, batch_labels, batch_weights in loader:
            logits = model(batch_maps.to(device)).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch_labels.to(device), reduction="none")
            loss = (loss * batch_weights.to(device)).sum() / batch_weights.sum()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    return model


def _cnn_scores(model, records, device: str):
    import numpy as np
    import torch

    with torch.no_grad():
        maps = torch.tensor(np.stack(records.map_64.to_list())[:, None], dtype=torch.float32).to(device)
        return torch.sigmoid(model(maps).squeeze(1)).cpu().numpy()


def train_cnn_all_data(frame, config, output, device: str = "cpu") -> dict:
    """Fit CNN on all eligible data for prospective/demo use only, not evaluation."""
    import json
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("CNN support requires PyTorch") from exc
    from .classifier import _child_table, _coverage_by_label, _labels, recording_features

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = recording_features(frame, config)
    usable = records[records.usable].copy()
    children = _child_table(usable, config)
    torch.manual_seed(config.seed)
    model = build_cnn(config.cnn_architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.cnn_learning_rate)
    maps = torch.tensor(np.stack(usable.map_64.to_list())[:, None], dtype=torch.float32)
    labels = torch.tensor(_labels(usable, config), dtype=torch.float32)
    weights = torch.tensor(1 / usable.groupby("participant_id").participant_id.transform("size").to_numpy(), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(maps, labels, weights), batch_size=config.cnn_batch_size, shuffle=True, generator=torch.Generator().manual_seed(config.seed))
    model.train()
    for _ in range(config.cnn_epochs):
        for batch_maps, batch_labels, batch_weights in loader:
            logits = model(batch_maps.to(device)).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch_labels.to(device), reduction="none")
            loss = (loss * batch_weights.to(device)).sum() / batch_weights.sum()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    torch.save({"state_dict": model.state_dict(), "config": asdict(config), "architecture": config.cnn_architecture, "checkpoint_id": "cnn-all-data-v1", "device": device, "evaluation_status": "not_evaluated_all_data_retrain"}, output / "cnn_all_data.pt")
    records.drop(columns=["features", "map_64"]).to_csv(output / "recording_coverage.csv", index=False)
    summary = {
        "purpose": "prospective/demo inference only; do not use this checkpoint for held-out evaluation",
        "children": int(len(children)), "recordings": int(len(usable)), "epochs": config.cnn_epochs,
        "device": device, "coverage_by_label": _coverage_by_label(records),
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _stratified_child_holdout(records, config) -> tuple[set[str], set[str]]:
    import numpy as np

    labels = records.groupby("participant_id").label.nunique()
    if (labels > 1).any():
        raise ValueError("a participant has conflicting labels")
    child_table = records.drop_duplicates("participant_id")[["participant_id", "label"]]
    rng = np.random.default_rng(config.seed)
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    for label in (config.negative_label, config.positive_label):
        ids = child_table.loc[child_table.label == label, "participant_id"].to_numpy()
        if len(ids) < 2:
            raise ValueError("need at least two children in each class for a held-out grouped split")
        rng.shuffle(ids)
        test_count = max(1, round(len(ids) * 0.25))
        test_ids.update(ids[:test_count].tolist())
        train_ids.update(ids[test_count:].tolist())
    return train_ids, test_ids


def _child_metrics(labels, scores) -> dict:
    import numpy as np

    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    predicted = (scores >= 0.5).astype(int)
    tn = int(((labels == 0) & (predicted == 0)).sum())
    fp = int(((labels == 0) & (predicted == 1)).sum())
    fn = int(((labels == 1) & (predicted == 0)).sum())
    tp = int(((labels == 1) & (predicted == 1)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    auc = _roc_auc(labels, scores)
    return {
        "n_test_children": int(len(labels)), "roc_auc": auc,
        "balanced_accuracy": None if sensitivity is None or specificity is None else (sensitivity + specificity) / 2,
        "sensitivity": sensitivity, "specificity": specificity,
        "confusion_matrix": [[tn, fp], [fn, tp]], "threshold": 0.5,
    }


def _roc_auc(labels, scores) -> float | None:
    import numpy as np

    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return None
    comparisons = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(comparisons + 0.5 * ties)
