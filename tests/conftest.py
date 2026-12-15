"""Shared fixtures: a small, fully known OpenEMR clinic in a temp database."""

import json
import sqlite3
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from noshow.ai.mock_predictor import MockPredictor
from noshow.config import GLOBAL_DEFAULTS, load_settings
from noshow.data.repository import (
    AppointmentService,
    GlobalsService,
    NoShowStore,
    OpenEMRReader,
    create_database,
)
from noshow.services.logging_setup import get_logger
from noshow.services.scoring_service import ScoringService
from noshow.services.worklist_service import WorklistService

ROOT = Path(__file__).resolve().parent.parent
DAY = "2026-12-21"  # the day the small clinic's test appointments are on
FRONT_DESK, ADMIN, BILLING = 2, 3, 4
MODEL_FILE = ROOT / "models/gb-2026-12.joblib"
needs_model = pytest.mark.skipif(
    not MODEL_FILE.exists(), reason="run python -m training.train first"
)


def _seed(db):
    conn = sqlite3.connect(db)
    conn.executemany(
        "INSERT INTO users (id, username, acl_role) VALUES (?,?,?)",
        [(2, "frontdesk1", "front_desk"), (3, "admin", "admin"), (4, "billing1", "billing")],
    )
    conn.executemany(
        "INSERT INTO globals (gl_name, gl_index, gl_value) VALUES (?,0,?)",
        [(k, "5" if k == "noshow_min_history" else v) for k, v in GLOBAL_DEFAULTS.items()],
    )
    # 10 patients; patient 1 has no voice consent; patient 10 has no DOB
    for pid in range(1, 11):
        conn.execute(
            "INSERT INTO patient_data (pid, fname, lname, DOB, phone_cell, hipaa_voice) "
            "VALUES (?,?,?,?,?,?)",
            (
                pid,
                "Ayesha" if pid == 3 else "Test",
                f"Patient{pid}",
                None if pid == 10 else f"{1950 + pid * 5}-06-15",
                f"0300-12345{pid:02d}",
                "NO" if pid == 1 else "YES",
            ),
        )
    # history: patient 2 missed 2 of 3, patient 3 attended 4 of 4
    eid = 100
    for pid, statuses in {2: "?@?", 3: "@@@@"}.items():
        for i, status in enumerate(statuses):
            eid += 1
            conn.execute(
                "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_facility, "
                "pc_eventDate, pc_startTime, pc_time, pc_apptstatus) VALUES (?,?,?,?,?,?,?)",
                (
                    eid,
                    str(pid),
                    3,
                    f"2026-0{i + 1}-10",
                    "10:00",
                    f"2026-0{i + 1}-01 09:00:00",
                    status,
                ),
            )
    # ten appointments on DAY (pc_eid 1..10, one per patient)
    for pid in range(1, 11):
        conn.execute(
            "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_facility, "
            "pc_eventDate, pc_startTime, pc_time, pc_apptstatus) VALUES (?,?,?,?,?,?,?)",
            (
                pid,
                str(pid),
                3,
                DAY,
                f"{8 + pid}:00",
                f"2026-12-{1 + pid:02d} 10:30:00",
                "x" if pid == 9 else "-",
            ),
        )
    conn.commit()
    conn.close()


@pytest.fixture
def clinic(tmp_path):
    db = tmp_path / "clinic.db"
    create_database(db)
    _seed(db)
    registry = [
        {"version_label": "rule-v1", "algorithm": "rule", "lifecycle_status": "ACTIVE"},
        {"version_label": "mock-1", "algorithm": "mock", "lifecycle_status": "PILOT"},
    ]
    if MODEL_FILE.exists():
        registry += json.loads((ROOT / "models/registry.json").read_text())[1:]
    store = NoShowStore(db)
    for entry in registry:
        store.register_model(entry)
    settings = replace(
        load_settings(),
        db_path=db,
        log_path=tmp_path / "noshow.log",
        registry_path=ROOT / "models/registry.json",
        model_path=MODEL_FILE,
        timeout_seconds=0.5,
        min_history=5,
        breaker_cooldown_seconds=60,
    )
    made = {
        "store": store,
        "reader": OpenEMRReader(db),
        "appts": AppointmentService(db),
        "globals": GlobalsService(db),
    }

    def service(predictor=None, **overrides):
        s = replace(settings, **overrides)
        predictor = MockPredictor() if predictor is None else predictor
        if predictor == "none":
            predictor = None
        scoring = ScoringService(s, made["reader"], store, predictor, get_logger(s.log_path))
        work = WorklistService(made["reader"], store, made["appts"], scoring, made["globals"])
        return scoring, work

    made.update(service=service, settings=settings, db=db, day=date.fromisoformat(DAY))
    yield made
    for key in ("store", "appts", "globals"):
        made[key].close()
    made["reader"].close()


def read_log(settings_or_path):
    path = getattr(settings_or_path, "log_path", settings_or_path)
    import logging

    for logger in logging.Logger.manager.loggerDict.values():
        for h in getattr(logger, "handlers", []):
            h.flush()
    return Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""


def scores_by_eid(result):
    return {d["pc_eid"]: d for d in result["decisions"]}
