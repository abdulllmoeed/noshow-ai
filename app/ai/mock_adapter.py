"""A scriptable fake model used in tests and failure-injection runs."""

import time

from app.ai.interface import AIComponentError, NoShowPredictor, PredictionResult


class MockNoShowPredictor(NoShowPredictor):
    """Behaviour is controlled by the `mode` argument.

    modes: normal, unavailable, slow, malformed, rule_breaking, auth_error
    """

    def __init__(self, mode="normal", probability=0.8, delay_seconds=0.0):
        self.mode = mode
        self.probability = probability
        self.delay_seconds = delay_seconds
        self.model_version = "mock-1.0"
        self.calls = []  # lets tests check what was sent to the "model"

    def predict(self, features: dict):
        self.calls.append(dict(features))
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if self.mode == "unavailable":
            raise AIComponentError("model service unavailable")
        if self.mode == "auth_error":
            raise AIComponentError("authentication failed (401)")
        if self.mode == "malformed":
            return {"garbage": True}  # not a PredictionResult on purpose
        if self.mode == "rule_breaking":
            return PredictionResult("maybe", 1.7, 1.7, self.model_version)
        p = self.probability
        return PredictionResult(
            prediction="no_show" if p >= 0.5 else "attend",
            no_show_probability=p,
            confidence=max(p, 1 - p),
            model_version=self.model_version,
        )
