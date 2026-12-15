"""RiskPredictor: the one interface every model or rule must implement.

Designed in Assignment 1 (Section 8.2). OutreachPolicy, the worklist and the
OpenEMR tables only ever see a RiskScore, never a concrete model class.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from noshow.features.feature_builder import FeatureVector


class AIComponentError(Exception):
    """The predictor could not produce a usable score."""


@dataclass(frozen=True)
class RiskScore:
    probability: Optional[float]  # None for the rule (it gives a flag, not a probability)
    flagged: bool  # rule-v1 decision; for models it is filled in by OutreachPolicy
    source: str  # "MODEL" or "RULE"
    model_version: str
    latency_ms: float = 0.0


class RiskPredictor(ABC):
    lifecycle = "ACTIVE"  # PILOT models rank the list but their % is not shown

    @abstractmethod
    def predict(self, vector: FeatureVector) -> RiskScore:
        """Score one appointment."""

    @abstractmethod
    def version(self) -> str:
        """Version label stored in noshow_model_version.version_label."""

    def predict_many(self, vectors):
        return [self.predict(v) for v in vectors]
