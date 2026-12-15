"""Group B - deterministic business rules."""

from app.ai.mock_adapter import MockNoShowPredictor
from app.rules.business_rules import apply_rules, can_overbook, reminder_action, risk_tier
from tests.conftest import read_log


def test_tc06_rules_same_output_every_time():
    outputs = {str(apply_rules(0.62, 1, 0)) for _ in range(10)}
    assert len(outputs) == 1


def test_rule_tiers_and_actions():
    assert risk_tier(0.60) == "high" and risk_tier(0.5999) == "medium"
    assert risk_tier(0.35) == "medium" and risk_tier(0.3499) == "low"
    assert reminder_action("high", 0) == "phone_call"
    assert reminder_action("medium", 1) == "sms_reminder"
    assert can_overbook("high", 0) and not can_overbook("high", 1)
    assert not can_overbook("medium", 0)


def test_tc07_rule_breaking_ai_output_blocked(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(mode="rule_breaking"))
    result = svc.predict(valid_request)
    assert result["source"] == "baseline"
    assert result["status"] == "pending_review"
    assert "invalid_output" in result["reason"]
    assert "invalid_output" in read_log(svc)


def test_tc08_workflow_runs_with_ai_flag_off(valid_request, make_service):
    mock = MockNoShowPredictor()
    result = make_service(mock, ai_enabled=False).predict(valid_request)
    assert result["ok"] and result["source"] == "baseline"
    assert result["reason"] == "ai_disabled"
    assert mock.calls == []


def test_baseline_checklist_points():
    from app.rules.baseline import baseline_predict

    risky = {"prior_no_shows": 3, "lead_time_days": 30, "sms_opt_in": 0, "age": 19}
    safe = {"prior_no_shows": 0, "lead_time_days": 3, "sms_opt_in": 1, "age": 50}
    assert baseline_predict(risky)["points"] == 5
    assert baseline_predict(risky)["prediction"] == "no_show"
    assert baseline_predict(safe)["points"] == 0
    assert baseline_predict(safe)["prediction"] == "attend"
