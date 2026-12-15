"""GradientBoostingPredictor: the local scikit-learn model behind RiskPredictor.

The model file is checked against the SHA-256 recorded in the model registry
(noshow_model_version.artifact_sha256) before it is loaded, so a corrupted or
swapped file is refused instead of silently producing scores.
"""

import hashlib
import time
from pathlib import Path

import joblib
import pandas as pd

from noshow.ai.predictor import AIComponentError, RiskPredictor, RiskScore
from noshow.features.feature_builder import FEATURE_ORDER


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GradientBoostingPredictor(RiskPredictor):
    def __init__(self, model_path: Path, expected_sha256: str):
        path = Path(model_path)
        if not path.exists():
            raise AIComponentError(f"model file missing: {path.name}")
        if sha256_of(path) != expected_sha256:
            raise AIComponentError(f"model file failed hash check: {path.name}")
        bundle = joblib.load(path)  # nosec - file verified by hash above
        self._model = bundle["model"]
        self._version = bundle["version"]
        if list(bundle["features"]) != list(FEATURE_ORDER):
            raise AIComponentError("model was trained on a different feature list")

    def version(self) -> str:
        return self._version

    def _frame(self, vectors):
        return pd.DataFrame([v.as_row() for v in vectors], columns=FEATURE_ORDER)

    def predict(self, vector) -> RiskScore:
        return self.predict_many([vector])[0]

    def predict_many(self, vectors):
        start = time.perf_counter()
        try:
            probs = self._model.predict_proba(self._frame(vectors))[:, 1]
        except Exception as exc:  # any sklearn/numpy failure becomes a handled error
            raise AIComponentError(f"model failed: {type(exc).__name__}") from exc
        each_ms = (time.perf_counter() - start) * 1000 / max(len(vectors), 1)
        return [
            RiskScore(
                probability=float(p),
                flagged=False,
                source="MODEL",
                model_version=self._version,
                latency_ms=each_ms,
            )
            for p in probs
        ]
