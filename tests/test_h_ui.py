"""Group H - user interface (system tests through Flask's test client)."""

from noshow.ai.mock_predictor import MockPredictor
from noshow.web.app import create_app
from tests.conftest import FRONT_DESK

HDR = {"X-User": str(FRONT_DESK)}


def _page(clinic, predictor, **kw):
    scoring, work = clinic["service"](predictor, **kw)
    scoring.nightly_rescore(clinic["day"])
    client = create_app(scoring, work).test_client()
    return client, client.get(f"/worklist?day={clinic['day']}", headers=HDR).get_data(True)


def test_tc35_ai_and_rule_results_labelled(clinic):
    _, ai_page = _page(clinic, MockPredictor(probability=0.8))
    assert "AI · mock-1" in ai_page and "(model estimate)" in ai_page
    clinic["globals"].set("noshow_predictor", "rule")
    _, rule_page = _page(clinic, MockPredictor())
    assert "Rule · rule-v1" in rule_page and "Rule only" in rule_page


def test_pilot_model_hides_percentage(clinic):
    mock = MockPredictor(probability=0.8)
    mock.lifecycle = "PILOT"
    _, page = _page(clinic, mock)
    assert "AI · mock-1 (pilot)" in page and "(model estimate)" not in page


def test_tc36_fallback_banner(clinic):
    scoring, work = clinic["service"](MockPredictor(mode="down"))
    for _ in range(3):  # three failures in a row open the circuit
        scoring.nightly_rescore(clinic["day"])
    page = create_app(scoring, work).test_client().get(
        f"/worklist?day={clinic['day']}", headers=HDR).get_data(True)
    assert "Model unavailable" in page and "Bookings and reminders still work" in page


def test_tc37_record_dismiss_regenerate_and_conflict(clinic):
    client, _ = _page(clinic, MockPredictor(probability=0.8))
    rows = client.get(f"/worklist?day={clinic['day']}&format=json", headers=HDR).get_json()
    ids = [r["score_id"] for r in rows["call_list"] + rows["needs_review"]]
    assert ids, "worklist should not be empty"
    first = ids[0]
    ok = client.post(f"/worklist/{first}/outcome", json={"outcome": "CONFIRMED",
                                                         "flag_useful": "YES"}, headers=HDR)
    assert ok.status_code == 200
    missing = client.post(f"/worklist/{first}/outcome", json={}, headers=HDR)
    assert missing.status_code == 400  # Save blocked until an outcome is chosen
    dismissed = client.post(f"/worklist/{first}/dismiss", json={"reason": "RELIABLE"},
                            headers=HDR)
    assert dismissed.status_code == 200
    # regenerate = the appointment is saved again -> re-scored, new current score
    eid = client.post("/hooks/appointment-saved/2").get_json()["decision"]["pc_eid"]
    assert eid == 2
    # U5: no call outcome on an appointment that is already cancelled
    clinic["appts"].update_status(2, "x")
    new_id = clinic["store"].current_scores([2])[0]["score_id"]
    conflict = client.post(f"/worklist/{new_id}/outcome", json={"outcome": "CONFIRMED"},
                           headers=HDR)
    assert conflict.status_code == 400 and "not allowed" in conflict.get_json()["error"]
