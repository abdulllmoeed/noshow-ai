"""Local logistic-regression model wrapped behind the predictor interface."""

import time
from pathlib import Path

import joblib
import numpy as np

from app.ai.interface import (
    FEATURES,
    AIComponentError,
    NoShowPredictor,
    PredictionResult,
)


class SklearnNoShowPredictor(NoShowPredictor):
    def __init__(self, model_path: Path):
        if not Path(model_path).exists():
            raise AIComponentError(f"model file not found: {Path(model_path).name}")
        bundle = joblib.load(model_path)
        self._model = bundle["model"]
        self.model_version = bundle.get("version", "lr-unknown")

    def predict(self, features: dict) -> PredictionResult:
        start = time.perf_counter()
        try:
            row = np.array([[float(features[name]) for name in FEATURES]])
            prob = float(self._model.predict_proba(row)[0][1])
        except (KeyError, ValueError, TypeError) as exc:
            raise AIComponentError(f"bad features for model: {exc}") from exc
        latency = (time.perf_counter() - start) * 1000
        return PredictionResult(
            prediction="no_show" if prob >= 0.5 else "attend",
            no_show_probability=prob,
            confidence=max(prob, 1 - prob),
            model_version=self.model_version,
            latency_ms=latency,
        )
