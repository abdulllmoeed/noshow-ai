"""Group C - AI component and adapter."""

from dataclasses import replace

import pytest

from app.ai.factory import build_predictor
from app.ai.interface import AIComponentError, PredictionResult
from app.ai.mock_adapter import MockNoShowPredictor
from app.ai.sklearn_adapter import SklearnNoShowPredictor
from app.rules.validation import validate_request
from app.services.privacy import features_for_model
from tests.conftest import THRESHOLD, read_log


def test_tc09_adapter_returns_standard_result(settings, valid_request):
    if not settings.model_path.exists():
        pytest.skip("train the model first: python scripts/train_model.py")
    model = SklearnNoShowPredictor(settings.model_path)
    res = model.predict(features_for_model(validate_request(valid_request)))
    assert isinstance(res, PredictionResult)
    assert 0 <= res.no_show_probability <= 1
    assert res.confidence >= 0.5 and res.model_version.startswith("lr-")
    assert res.latency_ms >= 0


def test_tc10_provider_swapped_by_config(settings, make_service, valid_request):
    mock_settings = replace(settings, ai_provider="mock")
    svc = make_service(build_predictor(mock_settings))
    result = svc.predict(valid_request)
    assert result["model_version"] == "mock-1.0"
    if settings.model_path.exists():
        svc2 = make_service(build_predictor(replace(settings, ai_provider="sklearn")))
        assert svc2.predict(valid_request)["model_version"].startswith("lr-")
    assert '"model_version": "mock-1.0"' in read_log(svc)


def test_unknown_provider_is_an_error(settings):
    with pytest.raises(ValueError):
        build_predictor(replace(settings, ai_provider="nope"))


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(AIComponentError):
        SklearnNoShowPredictor(tmp_path / "missing.joblib")


def test_tc11_malformed_response_handled(valid_request, make_service):
    result = make_service(MockNoShowPredictor(mode="malformed")).predict(valid_request)
    assert result["ok"] and result["source"] == "baseline"
    assert "did not return a PredictionResult" in result["reason"]


def test_tc12_high_confidence_auto_accepted(valid_request, make_service):
    mock = MockNoShowPredictor(probability=THRESHOLD + 0.05)
    result = make_service(mock).predict(valid_request)
    assert result["status"] == "applied" and result["source"] == "ai"


def test_tc13_low_confidence_goes_to_review(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(probability=THRESHOLD - 0.05))
    result = svc.predict(valid_request)
    assert result["status"] == "pending_review"
    assert [r["id"] for r in svc.repo.pending_reviews()] == [result["prediction_id"]]


def test_tc14_timeout_triggers_fallback(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(delay_seconds=1.0), ai_timeout_seconds=0.2)
    result = svc.predict(valid_request)
    assert result["source"] == "baseline" and result["reason"] == "timeout"
    assert result["latency_ms"] < 900
    assert '"reason": "timeout"' in read_log(svc)
