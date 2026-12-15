"""Group D - integration and data."""

import json

from app.ai.mock_adapter import MockNoShowPredictor
from app.web.app import create_app
from tests.conftest import read_log


def test_tc15_full_operation_through_ui(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(probability=0.82))
    client = create_app(svc).test_client()
    resp = client.post("/predict", data={k: str(v) for k, v in valid_request.items()})
    page = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "AI prediction" in page and "confidence 0.82" in page
    assert svc.repo.get_prediction(1)["source"] == "ai"


def test_tc16_result_stored_with_metadata(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(probability=0.9))
    svc.repo.add_appointment(101, 7, 3, "2026-12-20", "10:00")
    result = svc.predict(valid_request)
    row = svc.repo.get_prediction(result["prediction_id"])
    for key in ("prediction", "confidence", "model_version", "created_at", "pc_eid"):
        assert row[key] is not None
    assert row["pc_eid"] == 101


def test_tc17_logging_complete_and_safe(valid_request, make_service):
    valid_request.update(
        patient_name="Ali Khan", phone="0301-7654321", cnic="35202-1234567-1"
    )
    svc = make_service(MockNoShowPredictor(probability=0.9))
    svc.predict(valid_request)
    log = read_log(svc)
    last = json.loads(log.strip().splitlines()[-1].split(" ", 3)[3])
    for key in ("request_id", "prediction", "confidence", "latency_ms", "model_version"):
        assert key in last
    for secret in ("Ali Khan", "0301-7654321", "35202-1234567-1"):
        assert secret not in log


def test_tc18_review_decisions_saved_as_feedback(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(probability=0.6))  # conf 0.6 -> review
    first = svc.predict(valid_request)["prediction_id"]
    valid_request["appointment_id"] = 102
    second = svc.predict(valid_request)["prediction_id"]
    svc.review(first, "dr_sana", "reviewer", "accept")
    svc.review(second, "dr_sana", "reviewer", "correct", "low")
    fb = svc.repo.feedback_for(second)[0]
    assert fb["reviewer_id"] == "dr_sana" and fb["corrected_tier"] == "low"
    assert fb["created_at"]
    assert svc.repo.get_prediction(first)["status"] == "applied"
    assert svc.repo.get_prediction(second)["status"] == "corrected"


def test_tc19_existing_records_unchanged(valid_request, make_service):
    svc = make_service(MockNoShowPredictor(probability=0.9))
    svc.repo.add_patient(7, "A", "B", "0300-0000000", "M", 34, 1)
    svc.repo.add_appointment(101, 7, 3, "2026-12-20", "10:00")
    before = svc.repo.appointments_snapshot()
    svc.predict(valid_request)
    assert svc.repo.appointments_snapshot() == before
