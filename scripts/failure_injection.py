"""Cause each Assignment 1 failure scenario (Q3c, F1-F6) on purpose and print
what the system did. Runs on a copy of the simulation database.

usage: python -m scripts.failure_injection
"""

import json
import shutil
import tempfile
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

from noshow.ai.factory import build_predictor
from noshow.ai.mock_predictor import MockPredictor
from noshow.ai.predictor import AIComponentError
from noshow.config import load_settings
from noshow.data.repository import AppointmentService, GlobalsService, NoShowStore, OpenEMRReader
from noshow.features.feature_builder import FeatureError, validate_vector
from noshow.services.logging_setup import get_logger
from noshow.services.scoring_service import ScoringService
from noshow.services.worklist_service import WorklistService

ROOT = Path(__file__).resolve().parent.parent
EID_DAY = "2016-05-31"


def setup(tmp, predictor="real", **kw):
    db = tmp / "fi.db"
    if not db.exists():
        shutil.copy(ROOT / "data/openemr_sim.db", db)
    s = replace(load_settings(), db_path=db, log_path=tmp / "fi.log", **kw)
    reader, store = OpenEMRReader(db), NoShowStore(db)
    s = s.with_globals(reader.globals())
    if predictor == "real":
        predictor = build_predictor(s)
    scoring = ScoringService(s, reader, store, predictor, get_logger(s.log_path))
    work = WorklistService(reader, store, AppointmentService(db), scoring, GlobalsService(db))
    return scoring, work, reader, store


def summary(result, eid=None):
    d = next(
        (x for x in result["decisions"] if x["pc_eid"] == eid),
        result["decisions"][0] if result["decisions"] else {},
    )
    return {
        "source": d.get("source"),
        "band": d.get("risk_band"),
        "fallback_count": result["fallback"],
        "errors": len(result["errors"]),
    }


def main():
    tmp = Path(tempfile.mkdtemp())
    out = {}
    probe = setup(tmp)[2].active_appointment_ids(EID_DAY, EID_DAY)[:5]
    before = setup(tmp)[2].appointments_snapshot()

    # FI-1 (F2) model process down: three failures open the circuit
    scoring, work, *_ = setup(tmp, MockPredictor(mode="down"))
    steps = [summary(scoring.score_appointment(e), e) for e in probe[:4]]
    out["FI-1 model service down"] = {
        "per_call": steps,
        "breaker": scoring.breaker.state,
        "worklist_banner": work.worklist(2, date.fromisoformat(EID_DAY), 1)["state"],
    }

    # FI-2 (F5) too slow: 3 s model, 2 s limit
    scoring, *_ = setup(tmp, MockPredictor(delay=3.0), timeout_seconds=2.0)
    t = time.perf_counter()
    r = scoring.score_appointment(probe[0])
    out["FI-2 model slower than 2 s limit"] = {
        **summary(r, probe[0]),
        "seconds": round(time.perf_counter() - t, 2),
    }

    # FI-3 (F3) bad input: partial data sent straight to the service + patient with no DOB
    try:
        validate_vector({"pc_eid": 1, "age": "forty", "lead_days": -3})
    except FeatureError as exc:
        out["FI-3 malformed input straight to service"] = {"rejected": exc.code, "msg": str(exc)}

    # FI-4 (F4) output that breaks a rule: model returns p = 1.7
    scoring, *_ = setup(tmp, MockPredictor(mode="out_of_range"))
    out["FI-4 model returns p = 1.7"] = summary(scoring.score_appointment(probe[1]), probe[1])

    # FI-5 (F4) high score for a patient without voice consent / cancelled appointment
    import sqlite3

    conn = sqlite3.connect(tmp / "fi.db")
    pid = conn.execute(
        "SELECT pc_pid FROM openemr_postcalendar_events WHERE pc_eid=?", (probe[2],)
    ).fetchone()[0]
    conn.execute("UPDATE patient_data SET hipaa_voice='NO' WHERE pid=?", (pid,))
    conn.execute(
        "UPDATE openemr_postcalendar_events SET pc_apptstatus='x' WHERE pc_eid=?", (probe[3],)
    )
    conn.commit()
    conn.close()
    scoring, work, reader, store = setup(tmp, MockPredictor(probability=0.99))
    r = scoring.score_appointment(probe[2])
    listed = {x["pc_eid"] for x in work.worklist(2, date.fromisoformat(EID_DAY), 1)["call_list"]}
    out["FI-5 p = 0.99 but no consent / cancelled"] = {
        "no_consent_band": summary(r, probe[2])["band"],
        "no_consent_on_call_list": probe[2] in listed,
        "cancelled_scored": bool(store.current_scores([probe[3]])),
    }

    # FI-6 (F6/AI-03) tampered model file and a request for an external provider
    bad = tmp / "gb.joblib"
    shutil.copy(ROOT / "models/gb-2026-12.joblib", bad)
    bad.write_bytes(bad.read_bytes() + b"x")
    try:
        build_predictor(replace(load_settings(), model_path=bad))
    except AIComponentError as exc:
        scoring, work, *_ = setup(tmp, None)
        out["FI-6 tampered model file"] = {
            "refused": str(exc),
            **summary(scoring.score_appointment(probe[0]), probe[0]),
            "banner": work.worklist(2, date.fromisoformat(EID_DAY), 1)["state"]["mode"],
        }
    try:
        build_predictor(replace(load_settings(), predictor="openai"))
    except ValueError as exc:
        out["FI-7 external AI provider configured"] = {"refused": str(exc)}

    # FI-8 administrator switches to Rule only
    GlobalsService(tmp / "fi.db").set("noshow_predictor", "rule")
    scoring, work, *_ = setup(tmp)
    out["FI-8 switched to Rule only"] = {
        **summary(scoring.score_appointment(probe[0]), probe[0]),
        "banner": work.worklist(2, date.fromisoformat(EID_DAY), 1)["state"]["mode"],
    }

    after = setup(tmp)[2].appointments_snapshot()
    changed = [a["pc_eid"] for a, b in zip(before, after) if a != b]
    out["appointment rows changed by the AI during all of this"] = [
        e for e in changed if e not in (probe[3],)
    ]  # probe[3] was cancelled by US above
    print(json.dumps(out, indent=2))
    print("\n--- last log lines ---")
    print("\n".join((tmp / "fi.log").read_text().splitlines()[-8:]))


if __name__ == "__main__":
    main()
