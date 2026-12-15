"""Group D - integration and data."""

import json
import sqlite3
from pathlib import Path

import pytest

from noshow.ai.mock_predictor import MockPredictor
from noshow.web.app import create_app
from tests.conftest import ADMIN, FRONT_DESK, ROOT, read_log

SIM_DB = ROOT / "data/openemr_sim.db"


def test_tc15_full_operation_through_the_web(clinic):
    scoring, work = clinic["service"](MockPredictor(probability=0.8))
    client = create_app(scoring, work).test_client()
    conn = sqlite3.connect(clinic["db"])  # receptionist books: OpenEMR InsertEvent()
    conn.execute(
        "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_facility, "
        "pc_eventDate, pc_startTime, pc_time, pc_apptstatus) "
        "VALUES (50, '2', 3, ?, '15:00', '2026-11-25 11:00:00', '-')",
        (str(clinic["day"]),),
    )
    conn.commit()
    conn.close()
    hook = client.post("/hooks/appointment-saved/50").get_json()
    assert hook["decision"]["source"] == "MODEL"
    page = client.get(f"/worklist?day={clinic['day']}", headers={"X-User": str(FRONT_DESK)})
    assert page.status_code == 200 and "AI · mock-1" in page.get_data(as_text=True)


def test_tc16_score_stored_with_metadata(clinic):
    scoring, _ = clinic["service"](MockPredictor(probability=0.7))
    decision = scoring.score_appointment(3)["decisions"][0]
    row = clinic["store"].get_score(decision["score_id"])
    for key in (
        "pc_eid",
        "probability",
        "model_version_id",
        "run_id",
        "scored_at",
        "expires_at",
        "risk_band",
        "reason_codes",
    ):
        assert row[key] is not None, key
    run = clinic["store"].runs()[-1]
    # patient 10 on the same day has no DOB, so the run is honestly PARTIAL
    assert run["run_type"] == "ON_SAVE" and run["run_status"] == "PARTIAL"
    assert "E_NO_DOB" in run["error_codes"]


def test_tc17_logging_complete_and_safe(clinic):
    scoring, _ = clinic["service"](MockPredictor(probability=0.7))
    scoring.nightly_rescore(clinic["day"])
    log = read_log(clinic["settings"])
    line = json.loads(log.strip().splitlines()[-1].split(" ", 3)[3])
    for key in ("run_id", "pc_eid", "probability", "model_version", "latency_ms", "band"):
        assert key in line
    for private in ("Ayesha", "Patient3", "0300-1234503", "1965-06-15"):
        assert private not in log


def test_tc18_review_decisions_saved_as_feedback(clinic):
    scoring, work = clinic["service"](MockPredictor(probability=0.7))
    result = scoring.nightly_rescore(clinic["day"])
    ids = {d["pc_eid"]: d["score_id"] for d in result["decisions"]}
    work.record_outcome(FRONT_DESK, ids[2], "CALLBACK", flag_useful="YES")
    work.dismiss(FRONT_DESK, ids[3], "OTHER", note="patient phoned in already")
    a2, a3 = clinic["store"].actions_for(ids[2])[0], clinic["store"].actions_for(ids[3])[0]
    assert a2["user_id"] == FRONT_DESK and a2["status_written"] == "CALL" and a2["created_at"]
    assert a3["action_type"] == "DISMISS" and a3["note"] == "patient phoned in already"
    assert clinic["reader"].appointment_with_patient(2)["pc_apptstatus"] == "CALL"


def test_tc19_ai_never_changes_existing_records(clinic):
    before = clinic["reader"].appointments_snapshot()
    scoring, _ = clinic["service"](MockPredictor(probability=0.9))
    scoring.nightly_rescore(clinic["day"])
    assert clinic["reader"].appointments_snapshot() == before
    # AI-01 enforced by the database layer, not just by convention
    with pytest.raises(sqlite3.DatabaseError):
        clinic["store"].conn.execute("UPDATE openemr_postcalendar_events SET pc_apptstatus='x'")
    with pytest.raises(sqlite3.OperationalError):
        clinic["reader"].conn.execute("DELETE FROM noshow_risk_score")


@pytest.mark.skipif(not SIM_DB.exists(), reason="run python -m scripts.load_openemr_sim")
def test_feature_parity_training_vs_serving():
    """The FeatureBuilder must compute exactly what the training code computed."""
    from noshow.data.repository import OpenEMRReader
    from noshow.features.feature_builder import FEATURE_ORDER, FeatureBuilder
    from training.data_prep import load

    df = load()
    day = df[df.appt_day == "2016-05-25"]
    reader = OpenEMRReader(SIM_DB)
    builder = FeatureBuilder(reader)
    mismatches = []
    for row in day.itertuples():
        v = builder.build(int(row.appointment_id)).as_dict()
        diff = {k: (v[k], getattr(row, k)) for k in FEATURE_ORDER if v[k] != getattr(row, k)}
        if diff:
            mismatches.append((row.appointment_id, diff))
    reader.close()
    assert mismatches == [], f"{len(mismatches)} of {len(day)} differ, e.g. {mismatches[:3]}"


def test_retention_deletes_expired_scores(clinic):
    from datetime import datetime, timedelta, timezone

    scoring, work = clinic["service"](MockPredictor(probability=0.7))
    ids = [d["score_id"] for d in scoring.nightly_rescore(clinic["day"])["decisions"]]
    work.record_outcome(FRONT_DESK, ids[0], "CONFIRMED")
    removed = clinic["store"].delete_expired(
        datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=91)
    )
    assert removed == len(ids) - 1  # the one with a human action is kept for audit
    assert Path(clinic["settings"].log_path).exists() and ADMIN
