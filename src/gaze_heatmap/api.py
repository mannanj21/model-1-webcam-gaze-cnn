"""Optional FastAPI adapter for the classifier workflow.

Create the application in the deployment process so a model path is explicit;
the package never loads an all-data model implicitly.
"""

from __future__ import annotations

from pathlib import Path


def create_app(model_path: str | Path, model_type: str = "baseline"):
    if model_type not in {"baseline", "cnn"}:
        raise ValueError("model_type must be 'baseline' or 'cnn'")
    try:
        from fastapi import FastAPI, HTTPException
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - optional deployment dependency
        raise RuntimeError("API support requires: pip install -e '.[api]'") from exc
    if model_type == "baseline":
        from .classifier import predict_recordings as predictor
    elif model_type == "cnn":
        from .cnn import predict_cnn_recordings as predictor

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    app = FastAPI(title="Gaze heat-map research API", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_path": str(path), "model_type": model_type, "clinical_use": False}

    @app.post("/classifier/predict")
    def classifier_predict(payload: dict) -> dict:
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            raise HTTPException(status_code=422, detail="records must be a non-empty list of gaze sample objects")
        try:
            result = predictor(pd.DataFrame.from_records(records), path)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return result.__dict__

    @app.post("/classifier/preview-maps")
    def classifier_preview_maps(payload: dict) -> dict:
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            raise HTTPException(status_code=422, detail="records must be a non-empty list of gaze sample objects")
        try:
            if model_type == "baseline":
                import joblib
                checkpoint = joblib.load(path)
            else:
                import torch
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            from .classifier import recording_features
            from .settings import TrainingConfig
            prepared = recording_features(pd.DataFrame.from_records(records), TrainingConfig(**checkpoint["config"]))
            if prepared.participant_id.nunique() != 1:
                raise ValueError("preview accepts recordings for exactly one participant at a time")
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"recordings": [
            {
                "recording_id": row.recording_id, "experiment_id": row.experiment_id,
                "valid_samples": int(row.valid_samples), "attempted_samples": int(row.attempted_samples),
                "usable": bool(row.usable), "map": row.map_64.tolist() if row.usable else None,
            }
            for row in prepared.itertuples(index=False)
        ]}

    return app
