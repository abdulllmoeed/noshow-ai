"""Group H - user interface (system tests through the Flask test client)."""

from app.ai.mock_adapter import MockNoShowPredictor
from app.web.app import create_app


def _form(req):
    return {k: str(v) for k, v in req.items()}


def test_tc35_ai_and_rule_results_labelled(make_service, valid_request):
    ai_page = (
        create_app(make_service(MockNoShowPredictor(probability=0.9)))
        .test_client()
        .post("/predict", data=_form(valid_request))
        .get_data(True)
    )
    assert "AI prediction" in ai_page and "confidence 0.9" in ai_page
    rule_page = (
        create_app(make_service(ai_enabled=False))
        .test_client()
        .post("/predict", data=_form(valid_request))
        .get_data(True)
    )
    assert "Standard checklist used" in rule_page


def test_tc36_fallback_message_shown(make_service, valid_request):
    svc = make_service(MockNoShowPredictor(mode="unavailable"))
    page = create_app(svc).test_client().post("/predict", data=_form(valid_request)).get_data(True)
    assert "Standard checklist used" in page and "carry on as normal" in page


def test_tc37_accept_edit_reject_regenerate(make_service, valid_request):
    svc = make_service(MockNoShowPredictor(probability=0.6))
    client = create_app(svc).test_client()
    hdr = {"X-Role": "reviewer", "X-User": "dr_sana"}
    ids = []
    for i in range(3):
        valid_request["appointment_id"] = 300 + i
        ids.append(svc.predict(valid_request)["prediction_id"])
    assert (
        client.post(f"/review/{ids[0]}", json={"decision": "accept"}, headers=hdr).json["status"]
        == "applied"
    )
    assert (
        client.post(
            f"/review/{ids[1]}", json={"decision": "correct", "corrected_tier": "high"}, headers=hdr
        ).json["status"]
        == "corrected"
    )
    assert (
        client.post(f"/review/{ids[2]}", json={"decision": "reject"}, headers=hdr).json["status"]
        == "rejected"
    )
    # regenerate = submit the same appointment again
    again = client.post("/predict", json=valid_request)
    assert again.status_code == 200 and again.json["prediction_id"] == 4
    assert len(svc.repo.feedback_for(ids[2])) == 1
