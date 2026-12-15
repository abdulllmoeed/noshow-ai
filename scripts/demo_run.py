"""One complete real operation, from booking to the receptionist's recorded call.

  1. receptionist books an appointment (OpenEMR InsertEvent, simulated)
  2. OpenEMR fires 'appointment.saved' -> /hooks/appointment-saved/<pc_eid>
  3. FeatureBuilder -> GradientBoostingPredictor -> OutreachPolicy -> stored score
  4. receptionist opens the Outreach Worklist
  5. receptionist calls and records the outcome -> AppointmentService writes status

Runs on a copy of data/openemr_sim.db so the original stays untouched.
usage: python -m scripts.demo_run
"""

import json
import shutil
import sqlite3
import tempfile
from dataclasses import replace
from pathlib import Path

from noshow.ai.factory import build_predictor
from noshow.config import load_settings
from noshow.data.repository import AppointmentService, GlobalsService, NoShowStore, OpenEMRReader
from noshow.services.logging_setup import get_logger
from noshow.services.scoring_service import ScoringService
from noshow.services.worklist_service import WorklistService
from noshow.web.app import create_app

ROOT = Path(__file__).resolve().parent.parent
DAY = "2016-05-31"


def show(title, obj):
    print(f"\n=== {title} ===")
    print(json.dumps(obj, indent=2, default=str) if not isinstance(obj, str) else obj)


def main():
    tmp = Path(tempfile.mkdtemp())
    db = tmp / "openemr_sim.db"
    shutil.copy(ROOT / "data/openemr_sim.db", db)
    settings = replace(load_settings(), db_path=db, log_path=tmp / "noshow.log")
    reader, store = OpenEMRReader(db), NoShowStore(db)
    settings = settings.with_globals(reader.globals())
    scoring = ScoringService(
        settings, reader, store, build_predictor(settings), get_logger(settings.log_path)
    )
    work = WorklistService(reader, store, AppointmentService(db), scoring, GlobalsService(db))
    client = create_app(scoring, work).test_client()

    # nightly job already ran the night before (warms the day)
    nightly = scoring.nightly_rescore(__import__("datetime").date(2016, 5, 25))
    show(
        "Nightly re-score (run before the clinic day)",
        {k: nightly[k] for k in ("run_id", "scored", "fallback")}
        | {"errors": len(nightly["errors"])},
    )

    # 1. booking: a patient with a no-show history books 20 days ahead
    pid = 1000  # 3 earlier visits, 2 of them missed
    conn = sqlite3.connect(db)
    history = conn.execute(
        "SELECT pc_eventDate, pc_apptstatus FROM openemr_postcalendar_events "
        "WHERE pc_pid = ? ORDER BY pc_eventDate",
        (str(pid),),
    ).fetchall()
    conn.execute(
        "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_aid, pc_catid, "
        "pc_facility, pc_eventDate, pc_startTime, pc_time, pc_apptstatus) "
        "VALUES (9000001, ?, '1', 5, 39, ?, '15:30', '2016-05-11 10:05:00', '-')",
        (str(pid), DAY),
    )
    conn.commit()
    conn.close()
    show(
        "1. Booking saved by OpenEMR (pc_eid 9000001)",
        {
            "patient pid": pid,
            "visit day": DAY,
            "booked": "2016-05-11 10:05",
            "earlier visits (date, status)": history,
        },
    )

    # 2-3. event hook
    hook = client.post("/hooks/appointment-saved/9000001").get_json()
    show("2-3. appointment.saved hook -> score", hook)

    # 4. worklist
    page = client.get(f"/worklist?day={DAY}&format=json", headers={"X-User": "2"}).get_json()
    mine = [r for r in page["call_list"] + page["needs_review"] if r["pc_eid"] == 9000001]
    show(
        "4. Outreach Worklist for the day",
        {
            "state": page["state"],
            "call_list_size": len(page["call_list"]),
            "needs_review_size": len(page["needs_review"]),
            "budget (20% of active)": scoring.live.budget_pct,
            "this appointment": [
                {
                    k: r[k]
                    for k in (
                        "score_id",
                        "risk_band",
                        "needs_review",
                        "chip",
                        "shown_estimate",
                        "reasons",
                    )
                }
                for r in mine
            ],
        },
    )

    # 5. call outcome
    score_id = mine[0]["score_id"] if mine else hook["decision"]["score_id"]
    resp = client.post(
        f"/worklist/{score_id}/outcome",
        headers={"X-User": "2"},
        json={
            "outcome": "CONFIRMED",
            "flag_useful": "YES",
            "note": "Patient confirmed, will come at 15:30",
        },
    )
    status = reader.appointment_with_patient(9000001)["pc_apptstatus"]
    show(
        "5. Record Call Outcome",
        {
            "http": resp.status_code,
            "action": resp.get_json(),
            "pc_apptstatus now": status,
            "stored action": store.actions_for(score_id),
        },
    )
    show("Stored noshow_risk_score row", store.get_score(score_id))
    lines = Path(settings.log_path).read_text().splitlines()
    show(
        "Log lines for this appointment",
        "\n".join(line for line in lines if '"pc_eid": 9000001' in line),
    )


if __name__ == "__main__":
    main()
