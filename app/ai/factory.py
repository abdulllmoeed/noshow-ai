"""Pick the predictor named in configuration."""

from app.ai.interface import NoShowPredictor
from app.ai.mock_adapter import MockNoShowPredictor
from app.ai.remote_adapter import RemoteNoShowPredictor
from app.ai.sklearn_adapter import SklearnNoShowPredictor


def build_predictor(settings) -> NoShowPredictor:
    provider = settings.ai_provider.lower()
    if provider == "sklearn":
        return SklearnNoShowPredictor(settings.model_path)
    if provider == "mock":
        return MockNoShowPredictor()
    if provider == "remote":
        return RemoteNoShowPredictor(
            settings.remote_api_url,
            settings.remote_api_key,
            settings.ai_timeout_seconds,
        )
    raise ValueError(f"unknown AI provider '{settings.ai_provider}'")
