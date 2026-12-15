"""Group A - input validation (deterministic)."""

import pytest

from app.ai.mock_adapter import MockNoShowPredictor
from app.rules.validation import ValidationError, validate_request


def test_tc01_valid_input_is_accepted(valid_request, make_service):
    clean = validate_request(valid_request)
    assert clean["age"] == 34
    result = make_service().predict(valid_request)
    assert result["ok"] and "risk_tier" in result


def test_tc02_missing_field_rejected_and_ai_not_called(valid_request, make_service):
    del valid_request["lead_time_days"]
    mock = MockNoShowPredictor()
    result = make_service(mock).predict(valid_request)
    assert not result["ok"]
    assert any("lead_time_days" in e for e in result["errors"])
    assert mock.calls == []


@pytest.mark.parametrize("bad", ["abc", "12.5", None, True, [3]])
def test_tc03_wrong_type_rejected(valid_request, bad):
    valid_request["age"] = bad
    with pytest.raises(ValidationError) as exc:
        validate_request(valid_request)
    assert "age" in str(exc.value)


@pytest.mark.parametrize(
    "field,low,high", [("age", 0, 120), ("lead_time_days", 0, 365), ("appt_hour", 7, 20)]
)
def test_tc04_range_and_boundaries(valid_request, field, low, high):
    for ok in (low, high):
        valid_request[field] = ok
        assert validate_request(valid_request)[field] == ok
    for bad in (low - 1, high + 1):
        valid_request[field] = bad
        with pytest.raises(ValidationError):
            validate_request(valid_request)


def test_tc05_unsafe_and_oversized_input(valid_request, make_service):
    valid_request["note"] = "<script>alert(1)</script>call before 5"
    clean = validate_request(valid_request)
    assert "<script>" not in clean["note"]
    valid_request["note"] = "x" * 5000
    with pytest.raises(ValidationError):
        validate_request(valid_request)
    # the note never reaches the model
    mock = MockNoShowPredictor()
    valid_request["note"] = "<b>hi</b>"
    make_service(mock).predict(valid_request)
    assert "note" not in mock.calls[0]
