"""Group E - failure injection: each fault is caused on purpose."""

import shutil
from dataclasses import replace

import pytest

from noshow.ai.factory import build_predictor
from noshow.ai.mock_predictor import MockPredictor
from noshow.ai.predictor import AIComponentError
from noshow.features.feature_builder import FeatureError, validate_vector
from tests.conftest import FRONT_DESK, MODEL_FILE, needs_model, read_log, scores_by_eid


def test_tc20_model_down_falls_back_and_circuit_opens(clinic):
    mock = MockPredictor(mode="down")
    scoring, work = clinic["service"](mock)
    for eid in (2, 3, 4):
        assert scores_by_eid(scoring.score_appointment(eid))[eid]["source"] == "RULE"
    calls_before = len(mock.calls)
    scoring.score_appointment(5)
    assert len(mock.calls) == calls_before  # circuit open: model not even called
    state = work.worklist(FRONT_DESK, clinic["day"], 1)["state"]
    assert state["mode"] == "FALLBACK" and "not running" in state["detail"]
    assert clinic["store"].runs()[-1]["fallback_count"] > 0


def test_circuit_closes_again_after_recovery(clinic):
    clock = [0.0]
    scoring, _ = clinic["service"](MockPredictor(mode="down"))
    scoring.breaker.clock = lambda: clock[0]
    for eid in (2, 3, 4):
        scoring.score_appointment(eid)
    assert scoring.breaker.state == "open"
    clock[0] = 61.0  # cooldown passed; model fixed
    scoring.predictor.mode = "normal"
    assert scores_by_eid(scoring.score_appointment(2))[2]["source"] == "MODEL"
    assert scoring.breaker.state == "closed"


def test_tc21_response_too_slow(clinic):
    scoring, _ = clinic["service"](MockPredictor(delay=0.8), timeout_seconds=0.2)
    result = scoring.score_appointment(3)
    assert scores_by_eid(result)[3]["source"] == "RULE"
    assert "model_failure" in read_log(clinic["settings"])


def test_tc22_partial_data_sent_straight_to_service():
    with pytest.raises(FeatureError) as exc:
        validate_vector({"pc_eid": 5, "age": "forty"})
    assert exc.value.code == "E_MISSING"


def test_tc23_output_that_breaks_a_rule(clinic):
    scoring, _ = clinic["service"](MockPredictor(mode="out_of_range"))
    decision = scores_by_eid(scoring.score_appointment(2))[2]
    assert decision["source"] == "RULE" and decision["probability"] is None


def test_tc24_no_personal_data_reaches_the_model(clinic):
    mock = MockPredictor()
    scoring, _ = clinic["service"](mock)
    scoring.nightly_rescore(clinic["day"])
    sent = mock.calls[0].as_dict()
    assert set(sent) == {
        "pc_eid",
        "lead_days",
        "age",
        "booking_hour",
        "weekday",
        "facility_id",
        "prior_appts",
        "prior_noshows",
    }


@needs_model
def test_tc25_tampered_model_file_refused(clinic, tmp_path):
    bad = tmp_path / "gb.joblib"
    shutil.copy(MODEL_FILE, bad)
    with open(bad, "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(AIComponentError) as exc:
        build_predictor(replace(clinic["settings"], model_path=bad))
    assert "hash check" in str(exc.value)
    scoring, work = clinic["service"]("none")  # app starts anyway, without a model
    assert scores_by_eid(scoring.score_appointment(2))[2]["source"] == "RULE"
    assert work.worklist(FRONT_DESK, clinic["day"], 1)["state"]["mode"] == "FALLBACK"
