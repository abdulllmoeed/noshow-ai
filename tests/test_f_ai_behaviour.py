"""Group F - AI-specific behaviour, run against the real trained model."""

import pytest

from app.ai.mock_adapter import MockNoShowPredictor
from app.ai.sklearn_adapter import SklearnNoShowPredictor
from app.rules.business_rules import risk_tier
from tests.conftest import THRESHOLD


@pytest.fixture
def model(settings):
    if not settings.model_path.exists():
        pytest.skip("train the model first")
    return SklearnNoShowPredictor(settings.model_path)


def test_tc26_consistency_over_10_runs(model, make_service, valid_request):
    svc = make_service(model)
    probs = set()
    for i in range(10):
        valid_request["appointment_id"] = 200 + i
        probs.add(svc.predict(valid_request)["probability"])
    assert len(probs) == 1  # allowed variation: none (model is deterministic)


def test_tc27_small_input_changes(model, make_service, valid_request):
    svc = make_service(model)
    base = svc.predict(valid_request)
    # spacing / string form of the same values must give the same answer
    spaced = {k: f" {v} " for k, v in valid_request.items()}
    assert svc.predict(spaced)["probability"] == base["probability"]
    # one extra day of lead time should only nudge the risk
    valid_request["lead_time_days"] += 1
    nudged = svc.predict(valid_request)
    assert abs(nudged["probability"] - base["probability"]) < 0.02
    assert risk_tier(nudged["probability"]) == base["risk_tier"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"age": 0, "lead_time_days": 0, "prior_appointments": 1},
        {"age": 120, "lead_time_days": 365, "prior_appointments": 500,
         "prior_no_shows": 500},
        {"appt_hour": 20, "day_of_week": 6},
    ],
)
def test_tc28_boundary_and_rare_inputs(model, make_service, valid_request, overrides):
    valid_request.update(overrides)
    result = make_service(model).predict(valid_request)
    assert result["ok"]
    assert 0 <= result["probability"] <= 1


def test_tc29_confidence_exactly_at_threshold(make_service, valid_request):
    statuses = {
        make_service(MockNoShowPredictor(probability=THRESHOLD)).predict(
            valid_request
        )["status"]
        for _ in range(5)
    }
    # documented rule: confidence >= threshold is accepted
    assert statuses == {"applied"}


def test_tc30_new_patient_uses_traditional_method(make_service, valid_request):
    mock = MockNoShowPredictor()
    valid_request.update(prior_appointments=0, prior_no_shows=0)
    result = make_service(mock).predict(valid_request)
    assert result["source"] == "baseline" and result["reason"] == "no_history"
    assert mock.calls == []
