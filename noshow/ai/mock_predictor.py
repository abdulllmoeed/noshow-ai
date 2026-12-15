"""Scriptable fake predictor for tests and failure injection."""

import time

from noshow.ai.predictor import AIComponentError, RiskPredictor, RiskScore


class MockPredictor(RiskPredictor):
    """mode: normal | down | slow | malformed | out_of_range | by_vector"""

    def __init__(self, mode="normal", probability=0.5, delay=0.0, fn=None):
        self.mode, self.probability, self.delay, self.fn = mode, probability, delay, fn
        self.calls = []

    def version(self) -> str:
        return "mock-1"

    def predict(self, vector):
        self.calls.append(vector)
        if self.delay:
            time.sleep(self.delay)
        if self.mode == "down":
            raise AIComponentError("model service not running")
        if self.mode == "malformed":
            return {"p": "high"}  # wrong type on purpose
        if self.mode == "out_of_range":
            return RiskScore(1.7, False, "MODEL", self.version())
        p = self.fn(vector) if self.fn else self.probability
        return RiskScore(p, False, "MODEL", self.version())
