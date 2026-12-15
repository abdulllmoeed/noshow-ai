"""Group A - input validation (deterministic)."""

import pytest

from noshow.ai.mock_predictor import MockPredictor
from noshow.features.feature_builder import FeatureBuilder, FeatureError, validate_vector
from noshow.services.worklist_service import ActionRejected, clean_note
from tests.conftest import FRONT_DESK

GOOD = {"pc_eid": 1, "lead_days": 10, "age": 34, "booking_hour": 9, "weekday": 2,
        "facility_id": 3, "prior_appts": 4, "prior_noshows": 1}


def test_tc01_valid_appointment_accepted(clinic):
    vector = FeatureBuilder(clinic["reader"]).build(2)
    assert vector.prior_appts == 3 and vector.prior_noshows == 2  # patient 2 history
    assert vector.lead_days == 18 and vector.weekday == 0
    scoring, _ = clinic["service"]()
    result = scoring.score_appointment(2)
    assert all(e["pc_eid"] != 2 for e in result["errors"]) and result["scored"] >= 1


def test_tc02_missing_field_rejected_and_model_not_called(clinic):
    mock = MockPredictor()
    scoring, _ = clinic["service"](mock)
    result = scoring.score_appointment(10)  # patient 10 has no DOB
    assert {"pc_eid": 10, "code": "E_NO_DOB"} in result["errors"]
    assert 10 not in [v.pc_eid for v in mock.calls]
    with pytest.raises(FeatureError) as exc:
        validate_vector({k: v for k, v in GOOD.items() if k != "lead_days"})
    assert exc.value.code == "E_MISSING" and "lead_days" in str(exc.value)


@pytest.mark.parametrize("bad", ["abc", "12.5", True, [3], {"a": 1}])
def test_tc03_wrong_type_rejected(bad):
    with pytest.raises(FeatureError) as exc:
        validate_vector(dict(GOOD, age=bad))
    assert exc.value.code == "E_TYPE"


@pytest.mark.parametrize("field,low,high", [("age", 0, 120), ("lead_days", 0, 365),
                                            ("booking_hour", 0, 23), ("weekday", 0, 6)])
def test_tc04_out_of_range_rejected_boundaries_accepted(field, low, high):
    for ok in (low, high):
        assert getattr(validate_vector(dict(GOOD, **{field: ok})), field) == ok
    for bad in (low - 1, high + 1):
        with pytest.raises(FeatureError):
            validate_vector(dict(GOOD, **{field: bad}))
    with pytest.raises(FeatureError):  # impossible combination
        validate_vector(dict(GOOD, prior_appts=1, prior_noshows=2))


def test_tc05_unsafe_and_oversized_note(clinic):
    assert "<script>" not in clean_note("<script>alert(1)</script>call after 5")
    with pytest.raises(ActionRejected):
        clean_note("x" * 300)
    # free text is never part of what the model sees
    assert "pc_hometext" not in FeatureBuilder(clinic["reader"]).build(2).as_dict()
    scoring, work = clinic["service"]()
    score_id = scoring.score_appointment(2)["decisions"][0]["score_id"]
    action = work.record_outcome(FRONT_DESK, score_id, "CONFIRMED", note="<b>ok</b> thanks")
    saved = clinic["store"].actions_for(score_id)[0]
    assert action and saved["note"] == "ok thanks"
