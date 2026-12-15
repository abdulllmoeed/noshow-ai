"""Group E - failure injection. Each fault is caused on purpose."""

from dataclasses import replace

import pytest

from app.ai.factory import build_predictor
from app.ai.interface import AIComponentError
from app.ai.mock_adapter import MockNoShowPredictor
from app.ai.remote_adapter import RemoteNoShowPredictor
from app.web.app import create_app
from tests.conftest import read_log


def test_tc20_model_unavailable(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(mode="unavailable"))
    result = svc.predict(valid_request)
    assert result["ok"] and result["source"] == "baseline"
    assert "unavailable" in result["reason"]
    assert "WARNING" in read_log(svc)


def test_tc20b_remote_endpoint_unreachable(valid_request, make_service):
    # a real network failure: nothing listens on this port
    remote = RemoteNoShowPredictor("http://127.0.0.1:9/predict", "dummy-key", 0.3)
    result = make_service(remote).predict(valid_request)
    assert result["source"] == "baseline" and "remote call failed" in result["reason"]


def test_tc21_latency_over_limit(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(delay_seconds=0.6), ai_timeout_seconds=0.3)
    result = svc.predict(valid_request)
    assert result["reason"] == "timeout" and result["source"] == "baseline"


def test_tc22_partial_data_sent_straight_to_service(make_service):
    mock = MockNoShowPredictor()
    svc = make_service(mock)
    result = svc.predict({"appointment_id": 5, "age": "forty"})
    assert not result["ok"] and mock.calls == []
    assert "rejected_input" in read_log(svc)


def test_tc23_impossible_output_blocked(valid_request, make_service):
    result = make_service(MockNoShowPredictor(mode="rule_breaking")).predict(valid_request)
    assert result["source"] == "baseline" and result["status"] == "pending_review"


def test_tc24_sensitive_data_not_sent_to_model(valid_request, make_service):
    valid_request.update(patient_name="Ali Khan", cnic="35202-1234567-1", diagnosis="asthma")
    mock = MockNoShowPredictor()
    svc = make_service(mock)
    svc.predict(valid_request)
    sent = mock.calls[0]
    assert not {"patient_name", "cnic", "diagnosis", "patient_id"} & set(sent)
    assert "sensitive_fields_removed" in read_log(svc)


def test_tc25_bad_credentials(valid_request, make_service, settings):
    svc = make_service(MockNoShowPredictor(mode="auth_error"))
    assert svc.predict(valid_request)["source"] == "baseline"
    # remote provider with no key: refused at start-up, the app still runs
    with pytest.raises(AIComponentError) as exc:
        build_predictor(
            replace(settings, ai_provider="remote", remote_api_url="http://x", remote_api_key="")
        )
    assert "key" in str(exc.value)
    remote = RemoteNoShowPredictor("http://127.0.0.1:9/p", "sk-test-SECRET123", 0.3)
    svc2 = make_service(remote)
    svc2.predict(valid_request)
    assert "SECRET123" not in read_log(svc2)
    client = create_app(svc2).test_client()
    page = client.post("/predict", data={k: str(v) for k, v in valid_request.items()})
    assert "SECRET123" not in page.get_data(as_text=True)


def test_removed_fields_lists_only_fields_actually_sent():
    from app.services.privacy import removed_fields

    assert removed_fields({"note": "", "patient_id": 5, "age": 3}) == ["patient_id"]
