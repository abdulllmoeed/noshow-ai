"""The contract every no-show predictor must follow.

Business code only ever talks to `NoShowPredictor`. Swapping the model or the
provider (local scikit-learn model, a remote API, a mock for tests) means
writing a new adapter and changing one config value - nothing else.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

FEATURES = (
    "age",
    "lead_time_days",
    "prior_appointments",
    "prior_no_shows",
    "sms_opt_in",
    "day_of_week",
    "appt_hour",
)


class AIComponentError(Exception):
    """Raised by an adapter when the model cannot give a usable answer."""


@dataclass
class PredictionResult:
    prediction: str  # "no_show" or "attend"
    no_show_probability: float
    confidence: float
    model_version: str
    latency_ms: float = 0.0
    extra: dict = field(default_factory=dict)


class NoShowPredictor(ABC):
    """Adapter interface for the AI component."""

    model_version: str = "unknown"

    @abstractmethod
    def predict(self, features: dict) -> PredictionResult:
        """Return a prediction for one appointment's feature dict."""
