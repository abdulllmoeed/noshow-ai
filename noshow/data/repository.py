"""Data access. All SQL lives in this module.

Three separate connections mirror the three database users in Assignment 2:

  OpenEMRReader      read-only (SQLite `mode=ro`). FeatureBuilder and the
                     worklist read appointments and patients through it.
  NoShowStore        may write ONLY the noshow_ tables and the audit `log`
                     table. An SQLite authorizer refuses every other write,
                     which is how AI-01 ("the AI never changes an appointment")
                     is enforced in the data layer, not just by convention.
  AppointmentService stands in for OpenEMR's own AppointmentService. Only a
                     person's action on the worklist reaches it.

Every value goes into SQL as a ? parameter. The f-strings marked `nosec B608`
only insert a run of '?' marks for an IN (...) list or fixed column names,
never data, so bandit's "possible SQL injection" warning does not apply there.
"""

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from noshow.features.feature_builder import CANCELLED, FINAL_STATUSES, NO_SHOW

SCHEMA = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
WRITABLE_BY_AI = (
    "noshow_risk_score",
    "noshow_job_run",
    "noshow_model_version",
    "noshow_outreach_action",
    "log",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def create_database(db_path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.commit()
    conn.close()


def _connect(db_path, read_only=False):
    uri = f"file:{Path(db_path).resolve()}?mode={'ro' if read_only else 'rw'}"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


class OpenEMRReader:
    def __init__(self, db_path):
        self.conn = _connect(db_path, read_only=True)
        self._lock = threading.Lock()

    def _all(self, sql, args=()):
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def appointment_with_patient(self, pc_eid):
        rows = self._all(
            "SELECT e.pc_eid, e.pc_pid, e.pc_aid, e.pc_facility, e.pc_eventDate, "
            "e.pc_startTime, e.pc_time, e.pc_apptstatus, p.DOB, p.hipaa_voice "
            "FROM openemr_postcalendar_events e JOIN patient_data p ON p.pid = e.pc_pid "
            "WHERE e.pc_eid = ?",
            (pc_eid,),
        )
        return rows[0] if rows else None

    def history(self, pc_pid, before_day):
        marks = ",".join("?" * len(FINAL_STATUSES))
        rows = self._all(
            f"SELECT pc_apptstatus FROM openemr_postcalendar_events "  # nosec B608
            f"WHERE pc_pid = ? AND pc_eventDate < ? AND pc_apptstatus IN ({marks})",
            (str(pc_pid), before_day, *FINAL_STATUSES),
        )
        return len(rows), sum(r["pc_apptstatus"] == NO_SHOW for r in rows)

    def active_appointment_ids(self, first_day, last_day):
        marks = ",".join("?" * len(CANCELLED))
        rows = self._all(
            f"SELECT pc_eid FROM openemr_postcalendar_events WHERE pc_eventDate "  # nosec B608
            f"BETWEEN ? AND ? AND pc_apptstatus NOT IN ({marks}) ORDER BY pc_eid",
            (first_day, last_day, *CANCELLED),
        )
        return [r["pc_eid"] for r in rows]

    def day_consent(self, day):
        """{pc_eid: hipaa_voice} for one day in a single query."""
        return {
            r["pc_eid"]: r["hipaa_voice"]
            for r in self._all(
                "SELECT e.pc_eid, p.hipaa_voice FROM openemr_postcalendar_events e "
                "JOIN patient_data p ON p.pid = e.pc_pid WHERE e.pc_eventDate = ?",
                (day,),
            )
        }

    def finished_appointment_count(self):
        marks = ",".join("?" * len(FINAL_STATUSES))
        return self._all(
            f"SELECT COUNT(*) AS n FROM openemr_postcalendar_events "  # nosec B608
            f"WHERE pc_apptstatus IN ({marks})",
            FINAL_STATUSES,
        )[0]["n"]

    def appointments_snapshot(self):
        return self._all("SELECT * FROM openemr_postcalendar_events ORDER BY pc_eid")

    def close(self):
        self.conn.close()

    def reminders_due(self, day):
        """What OpenEMR's reminder runner would select (FR-04 check)."""
        return [
            r["pc_eid"]
            for r in self._all(
                "SELECT pc_eid FROM openemr_postcalendar_events WHERE pc_eventDate = ? "
                "AND pc_apptstatus NOT IN ('x','%') ORDER BY pc_eid",
                (day,),
            )
        ]

    def globals(self):
        return {r["gl_name"]: r["gl_value"] for r in self._all("SELECT * FROM globals")}

    def user(self, user_id):
        rows = self._all("SELECT * FROM users WHERE id = ?", (user_id,))
        return rows[0] if rows else None

    def worklist_rows(self, first_day, last_day):
        """Current scores joined with appointment and patient, for display only."""
        return self._all(
            "SELECT s.*, v.version_label AS model_version_label, e.pc_eventDate, "  # nosec B608
            "e.pc_startTime, e.pc_apptstatus, e.pc_aid, p.fname, p.lname, p.pid, p.DOB "
            "FROM noshow_risk_score s "
            "LEFT JOIN noshow_model_version v ON v.model_version_id = s.model_version_id "
            "JOIN openemr_postcalendar_events e ON e.pc_eid = s.pc_eid "
            "JOIN patient_data p ON p.pid = e.pc_pid "
            "WHERE s.is_current = 1 AND e.pc_eventDate BETWEEN ? AND ? "
            # D-07: a score can outlive a cancellation made after scoring
            f"AND e.pc_apptstatus NOT IN ({','.join('?' * len(CANCELLED))}) "
            "ORDER BY e.pc_eventDate, s.score_id",
            (first_day, last_day, *CANCELLED),
        )


def _ai_write_guard(action, table, *_):
    if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
        return sqlite3.SQLITE_OK if table in WRITABLE_BY_AI else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class NoShowStore:
    def __init__(self, db_path):
        self.conn = _connect(db_path)
        self.conn.set_authorizer(_ai_write_guard)
        self._lock = threading.Lock()  # lesson from defect D-01

    def _write(self, sql, args=()):
        with self._lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur.lastrowid

    def _all(self, sql, args=()):
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ---- model registry ----
    def register_model(self, entry: dict) -> int:
        existing = self._all(
            "SELECT model_version_id FROM noshow_model_version " "WHERE version_label = ?",
            (entry["version_label"],),
        )
        if existing:
            return existing[0]["model_version_id"]
        cols = [
            "version_label",
            "algorithm",
            "artifact_uri",
            "artifact_sha256",
            "trained_from",
            "trained_to",
            "roc_auc",
            "recall_at_budget",
            "min_group_recall_ratio",
            "gate_status",
            "lifecycle_status",
        ]
        return self._write(
            f"INSERT INTO noshow_model_version ({','.join(cols)}, created_at) "  # nosec B608
            f"VALUES ({','.join('?' * len(cols))}, ?)",
            [entry.get(c) for c in cols] + [now_iso()],
        )

    def model_version_id(self, label):
        rows = self._all(
            "SELECT model_version_id FROM noshow_model_version " "WHERE version_label = ?", (label,)
        )
        return rows[0]["model_version_id"] if rows else None

    def model_versions(self):
        return self._all("SELECT * FROM noshow_model_version ORDER BY model_version_id")

    # ---- job runs ----
    def start_run(self, run_type, model_version_id):
        return self._write(
            "INSERT INTO noshow_job_run (model_version_id, run_type, started_at) " "VALUES (?,?,?)",
            (model_version_id, run_type, now_iso()),
        )

    def finish_run(self, run_id, scored, fallback, errors, error_codes):
        status = "OK" if not errors and not fallback else ("FAILED" if scored == 0 else "PARTIAL")
        self._write(
            "UPDATE noshow_job_run SET finished_at=?, scored_count=?, fallback_count=?, "
            "error_count=?, run_status=?, error_codes=? WHERE run_id=?",
            (now_iso(), scored, fallback, errors, status, json.dumps(error_codes), run_id),
        )

    def runs(self):
        return self._all("SELECT * FROM noshow_job_run ORDER BY run_id")

    # ---- scores ----
    def save_score(self, pc_eid, model_version_id, run_id, decision, retention_days):
        with self._lock:
            self.conn.execute(
                "UPDATE noshow_risk_score SET is_current = 0 "
                "WHERE pc_eid = ? AND is_current = 1",
                (pc_eid,),
            )
            scored = datetime.now(timezone.utc).replace(tzinfo=None)
            cur = self.conn.execute(
                "INSERT INTO noshow_risk_score (pc_eid, model_version_id, run_id, source, "
                "probability, risk_band, needs_review, reason_codes, is_current, "
                "scored_at, expires_at) VALUES (?,?,?,?,?,?,?,?,1,?,?)",
                (
                    pc_eid,
                    model_version_id,
                    run_id,
                    decision["source"],
                    decision["probability"],
                    decision["risk_band"],
                    int(decision["needs_review"]),
                    json.dumps(decision["reason_codes"]),
                    scored.isoformat(timespec="seconds"),
                    (scored + timedelta(days=retention_days)).isoformat(timespec="seconds"),
                ),
            )
            self.conn.commit()
            return cur.lastrowid

    def get_score(self, score_id):
        rows = self._all("SELECT * FROM noshow_risk_score WHERE score_id = ?", (score_id,))
        return rows[0] if rows else None

    def current_scores(self, pc_eids):
        if not pc_eids:
            return []
        marks = ",".join("?" * len(pc_eids))
        return self._all(
            f"SELECT * FROM noshow_risk_score WHERE is_current = 1 "
            f"AND pc_eid IN ({marks})",  # nosec B608
            list(pc_eids),
        )

    def update_bands(self, updates):
        """Re-rank after a day's scores change: [(band, needs_review, score_id)]."""
        with self._lock:
            self.conn.executemany(
                "UPDATE noshow_risk_score SET risk_band=?, needs_review=? " "WHERE score_id=?",
                updates,
            )
            self.conn.commit()

    def delete_expired(self, now=None):
        stamp = (now or datetime.now(timezone.utc).replace(tzinfo=None)).isoformat()
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM noshow_risk_score WHERE expires_at < ? AND score_id NOT IN "
                "(SELECT score_id FROM noshow_outreach_action)",
                (stamp,),
            )
            self.conn.commit()
            return cur.rowcount

    # ---- human actions and audit ----
    def save_action(
        self,
        score_id,
        user_id,
        action_type,
        outcome=None,
        reason=None,
        status_written=None,
        flag_useful=None,
        note=None,
    ):
        return self._write(
            "INSERT INTO noshow_outreach_action (score_id, user_id, action_type, "
            "outcome_option_id, dismiss_reason_id, status_written, flag_useful, note, "
            "created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                score_id,
                user_id,
                action_type,
                outcome,
                reason,
                status_written,
                flag_useful,
                note,
                now_iso(),
            ),
        )

    def actions_for(self, score_id):
        return self._all("SELECT * FROM noshow_outreach_action WHERE score_id = ?", (score_id,))

    def audit(self, user, event, comments, success=True, patient_id=None):
        self._write(
            "INSERT INTO log (date, event, category, user, comments, patient_id, "
            "success) VALUES (?,?,'noshow',?,?,?,?)",
            (now_iso(), event, user, comments, patient_id, int(success)),
        )

    def audit_entries(self):
        return self._all("SELECT * FROM log WHERE category = 'noshow' ORDER BY id")

    def close(self):
        self.conn.close()


class AppointmentService:
    """Stand-in for OpenEMR's AppointmentService::updateAppointmentStatus()."""

    def __init__(self, db_path):
        self.conn = _connect(db_path)
        self._lock = threading.Lock()

    def update_status(self, pc_eid, status):
        with self._lock:
            self.conn.execute(
                "UPDATE openemr_postcalendar_events SET pc_apptstatus = ? " "WHERE pc_eid = ?",
                (status, pc_eid),
            )
            self.conn.commit()

    def close(self):
        self.conn.close()


class GlobalsService:
    """Stand-in for OpenEMR's own settings code (admin saves to `globals`)."""

    def __init__(self, db_path):
        self.conn = _connect(db_path)

    def set(self, name, value):
        self.conn.execute(
            "INSERT OR REPLACE INTO globals (gl_name, gl_index, gl_value) " "VALUES (?, 0, ?)",
            (name, str(value)),
        )
        self.conn.commit()

    def close(self):
        self.conn.close()
