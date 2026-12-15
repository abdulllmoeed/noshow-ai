"""Data access layer.

A small SQLite database that copies the shape of the OpenEMR tables we use
(`openemr_postcalendar_events` for appointments, `patient_data` for patients)
plus the three new tables added in Assignment 2: ai_prediction,
review_feedback and audit_log. Only this module writes SQL.
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS patient_data (
    pid INTEGER PRIMARY KEY,
    fname TEXT, lname TEXT, phone_cell TEXT, sex TEXT, age INTEGER,
    sms_opt_in INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS openemr_postcalendar_events (
    pc_eid INTEGER PRIMARY KEY,
    pc_pid INTEGER REFERENCES patient_data(pid),
    pc_aid INTEGER,                -- provider id
    pc_eventDate TEXT,
    pc_startTime TEXT,
    pc_apptstatus TEXT DEFAULT '-',
    is_overbook INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS ai_prediction (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    pc_eid INTEGER REFERENCES openemr_postcalendar_events(pc_eid),
    source TEXT NOT NULL,           -- ai | baseline
    prediction TEXT, probability REAL, confidence REAL,
    model_version TEXT, risk_tier TEXT, reminder_action TEXT,
    overbook_allowed INTEGER, status TEXT, reason TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER REFERENCES ai_prediction(id),
    reviewer_id TEXT NOT NULL, decision TEXT NOT NULL,
    corrected_tier TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT, action TEXT, allowed INTEGER, created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Repository:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # one connection is shared by the web server's threads, so every
        # write goes through this lock (defect D-01, found by TC-32)
        self._lock = threading.Lock()

    # ---- existing OpenEMR-style tables (read mostly) ---------------------
    def add_patient(self, pid, fname, lname, phone, sex, age, sms_opt_in):
        self.conn.execute(
            "INSERT OR REPLACE INTO patient_data VALUES (?,?,?,?,?,?,?)",
            (pid, fname, lname, phone, sex, age, sms_opt_in),
        )
        self.conn.commit()

    def add_appointment(self, eid, pid, provider, date, time):
        self.conn.execute(
            "INSERT OR REPLACE INTO openemr_postcalendar_events "
            "(pc_eid, pc_pid, pc_aid, pc_eventDate, pc_startTime) VALUES (?,?,?,?,?)",
            (eid, pid, provider, date, time),
        )
        self.conn.commit()

    def appointments_snapshot(self):
        rows = self.conn.execute(
            "SELECT * FROM openemr_postcalendar_events ORDER BY pc_eid"
        ).fetchall()
        return [dict(r) for r in rows]

    def overbooks_in_slot(self, provider, date, time) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM openemr_postcalendar_events "
            "WHERE pc_aid=? AND pc_eventDate=? AND pc_startTime=? AND is_overbook=1",
            (provider, date, time),
        ).fetchone()
        return row[0]

    # ---- new AI tables ---------------------------------------------------
    def save_prediction(self, record: dict) -> int:
        with self._lock:
            return self._insert_prediction(record)

    def _insert_prediction(self, record: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO ai_prediction (request_id, pc_eid, source, prediction, "
            "probability, confidence, model_version, risk_tier, reminder_action, "
            "overbook_allowed, status, reason, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                record["request_id"],
                record["appointment_id"],
                record["source"],
                record["prediction"],
                record["probability"],
                record.get("confidence"),
                record["model_version"],
                record["risk_tier"],
                record["reminder_action"],
                int(record["overbook_allowed"]),
                record["status"],
                record.get("reason", ""),
                _now(),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_prediction(self, prediction_id):
        row = self.conn.execute(
            "SELECT * FROM ai_prediction WHERE id=?", (prediction_id,)
        ).fetchone()
        return dict(row) if row else None

    def pending_reviews(self):
        rows = self.conn.execute(
            "SELECT * FROM ai_prediction WHERE status='pending_review' ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    def set_status(self, prediction_id, status):
        self.conn.execute("UPDATE ai_prediction SET status=? WHERE id=?", (status, prediction_id))
        self.conn.commit()

    def save_feedback(self, prediction_id, reviewer_id, decision, corrected_tier=None):
        cur = self.conn.execute(
            "INSERT INTO review_feedback (prediction_id, reviewer_id, decision, "
            "corrected_tier, created_at) VALUES (?,?,?,?,?)",
            (prediction_id, reviewer_id, decision, corrected_tier, _now()),
        )
        self.conn.commit()
        return cur.lastrowid

    def feedback_for(self, prediction_id):
        rows = self.conn.execute(
            "SELECT * FROM review_feedback WHERE prediction_id=?", (prediction_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def audit(self, user_id, action, allowed):
        with self._lock:
            self._insert_audit(user_id, action, allowed)

    def _insert_audit(self, user_id, action, allowed):
        self.conn.execute(
            "INSERT INTO audit_log (user_id, action, allowed, created_at) " "VALUES (?,?,?,?)",
            (user_id, action, int(allowed), _now()),
        )
        self.conn.commit()

    def close(self):
        self.conn.close()

    def audit_entries(self):
        return [dict(r) for r in self.conn.execute("SELECT * FROM audit_log")]
