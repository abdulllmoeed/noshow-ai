"""Outreach Worklist and Record Call Outcome (Assignment 2, Section 4.1).

Every action here is a PERSON's action. The AI never reaches
AppointmentService; only a receptionist recording an outcome does (AI-01).
"""

import html
import json
import re
from datetime import date, timedelta

from noshow.config import GLOBAL_DEFAULTS

WORKLIST_ROLES = {"front_desk", "admin"}  # OpenEMR ACL patients/appt
ADMIN_ROLES = {"admin"}

# list_options 'noshow_outcome' -> appointment status written (None = unchanged)
OUTCOME_STATUS = {"CONFIRMED": "*", "CALLBACK": "CALL", "CANCELLED": "x", "NO_ANSWER": None}
DISMISS_REASONS = {"ALREADY_CONFIRMED", "RELIABLE", "DUPLICATE", "OTHER"}
# statuses where a call outcome no longer makes sense (A2 review point U5)
CLOSED_STATUSES = {"x", "%", "@", "~", ">", "?"}
MAX_NOTE = 255


class AccessDenied(PermissionError):
    pass


class ActionRejected(ValueError):
    pass


def clean_note(note):
    if not note:
        return None
    text = html.escape(re.sub(r"<[^>]*>", "", str(note)).strip())
    if len(text) > MAX_NOTE:
        raise ActionRejected(f"note is longer than {MAX_NOTE} characters")
    return text or None


class WorklistService:
    def __init__(self, reader, store, appointments, scoring, globals_service=None):
        self.reader, self.store, self.appointments = reader, store, appointments
        self.scoring = scoring
        self.globals_service = globals_service

    # ---------------------------------------------------------- access
    def _require(self, user_id, roles, action):
        user = self.reader.user(user_id)
        allowed = user is not None and user["acl_role"] in roles
        self.store.audit(
            user["username"] if user else f"unknown:{user_id}",
            action,
            "allowed" if allowed else "denied",
            success=allowed,
        )
        if not allowed:
            raise AccessDenied(f"user {user_id} may not {action}")
        return user

    # ---------------------------------------------------------- views
    def worklist(self, user_id, first_day: date, days=None):
        self._require(user_id, WORKLIST_ROLES, "view_worklist")
        days = days or self.scoring.settings.horizon_days
        last_day = first_day + timedelta(days=days - 1)
        rows = self.reader.worklist_rows(first_day.isoformat(), last_day.isoformat())
        pilot = getattr(self.scoring.predictor, "lifecycle", "ACTIVE") == "PILOT"
        for r in rows:
            r["reasons"] = json.loads(r["reason_codes"] or "[]")
            if r["source"] == "MODEL":
                r["chip"] = f"AI · {r['model_version_label']}" + (" (pilot)" if pilot else "")
                # a PILOT model failed calibration: its number must not be shown
                r["shown_estimate"] = None if pilot else r["probability"]
            else:
                r["chip"], r["shown_estimate"] = "Rule · rule-v1", None
        call = [r for r in rows if r["risk_band"] in ("HIGH", "FLAGGED")]
        review = [r for r in rows if r["needs_review"]]
        call.sort(key=lambda r: (r["pc_eventDate"], -(r["probability"] or 0)))
        review.sort(key=lambda r: (r["pc_eventDate"], -(r["probability"] or 0)))
        return {"state": self.scoring.mode(), "call_list": call, "needs_review": review}

    def monitoring(self, user_id):
        self._require(user_id, ADMIN_ROLES, "view_monitoring")
        return {"versions": self.store.model_versions(), "runs": self.store.runs()[-20:]}

    def read_log(self, user_id, path):
        self._require(user_id, ADMIN_ROLES, "read_ai_log")
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def set_config(self, user_id, name, value):
        self._require(user_id, ADMIN_ROLES, f"set_config:{name}")
        if name not in GLOBAL_DEFAULTS:
            raise ActionRejected(f"unknown setting {name}")
        if name == "noshow_predictor" and value not in ("gb", "rule"):
            raise ActionRejected("scoring method must be 'gb' or 'rule'")
        self.globals_service.set(name, value)

    # ---------------------------------------------------------- actions
    def record_outcome(self, user_id, score_id, outcome, flag_useful=None, note=None):
        user = self._require(user_id, WORKLIST_ROLES, f"record_outcome:{score_id}")
        score, appt = self._score_and_appt(score_id)
        if outcome not in OUTCOME_STATUS:
            raise ActionRejected("choose what happened on the call")
        if appt["pc_apptstatus"] in CLOSED_STATUSES:
            raise ActionRejected(
                f"appointment status is '{appt['pc_apptstatus']}', outcome not allowed"
            )
        if flag_useful not in (None, "YES", "NO", "UNSURE"):
            raise ActionRejected("flag_useful must be YES, NO or UNSURE")
        status = OUTCOME_STATUS[outcome]
        if status is not None:
            self.appointments.update_status(appt["pc_eid"], status)
        return self.store.save_action(
            score_id,
            user["id"],
            "CALL_OUTCOME",
            outcome=outcome,
            status_written=status,
            flag_useful=flag_useful,
            note=clean_note(note),
        )

    def dismiss(self, user_id, score_id, reason, note=None):
        user = self._require(user_id, WORKLIST_ROLES, f"dismiss:{score_id}")
        self._score_and_appt(score_id)
        if reason not in DISMISS_REASONS:
            raise ActionRejected("choose a reason for dismissing")
        note = clean_note(note)
        if reason == "OTHER" and not note:
            raise ActionRejected("reason OTHER needs a short note")
        return self.store.save_action(score_id, user["id"], "DISMISS", reason=reason, note=note)

    def _score_and_appt(self, score_id):
        score = self.store.get_score(score_id)
        if score is None:
            raise ActionRejected(f"score {score_id} not found")
        return score, self.reader.appointment_with_patient(score["pc_eid"])
