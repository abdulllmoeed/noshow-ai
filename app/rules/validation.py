"""Input and output validation.

Input checks run before the AI is called (layer 2 - the web form is layer 1).
Output checks run on whatever the AI adapter hands back.
"""

import html
import re

from app.ai.interface import PredictionResult

MAX_NOTE_LENGTH = 500

# field -> (type, minimum, maximum)
NUMERIC_FIELDS = {
    "appointment_id": (int, 1, 10**9),
    "patient_id": (int, 1, 10**9),
    "age": (int, 0, 120),
    "lead_time_days": (int, 0, 365),
    "prior_appointments": (int, 0, 500),
    "prior_no_shows": (int, 0, 500),
    "sms_opt_in": (int, 0, 1),
    "day_of_week": (int, 0, 6),
    "appt_hour": (int, 7, 20),
}

ALLOWED_PREDICTIONS = {"no_show", "attend"}


class ValidationError(Exception):
    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def _to_int(value):
    """Accept ints and whole-number strings, reject everything else."""
    if isinstance(value, bool):
        raise TypeError("boolean is not a number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        return int(value)
    raise TypeError(f"expected a whole number, got {value!r}")


def sanitize_text(text: str) -> str:
    """Strip tags and escape what is left; cut to the maximum length."""
    text = re.sub(r"<[^>]*>", "", str(text))
    return html.escape(text.strip())[:MAX_NOTE_LENGTH]


def validate_request(raw: dict) -> dict:
    """Return a clean copy of the request or raise ValidationError."""
    if not isinstance(raw, dict):
        raise ValidationError(["request must be a JSON object"])
    errors, clean = [], {}
    for name, (_kind, low, high) in NUMERIC_FIELDS.items():
        if name not in raw or raw[name] in (None, ""):
            errors.append(f"missing required field '{name}'")
            continue
        try:
            value = _to_int(raw[name])
        except TypeError:
            errors.append(f"field '{name}' must be a whole number")
            continue
        if not low <= value <= high:
            errors.append(f"field '{name}' must be between {low} and {high}")
            continue
        clean[name] = value

    if not errors and clean["prior_no_shows"] > clean["prior_appointments"]:
        errors.append("prior_no_shows cannot be more than prior_appointments")

    note = raw.get("note", "")
    if note and len(str(note)) > MAX_NOTE_LENGTH * 4:
        errors.append("note is far too long")
    clean["note"] = sanitize_text(note) if note else ""

    # keep the sensitive fields here; privacy.py removes them before the AI call
    for key in ("patient_name", "phone", "cnic", "diagnosis"):
        if key in raw:
            clean[key] = raw[key]

    if errors:
        raise ValidationError(errors)
    return clean


def validate_output(result) -> list:
    """Return a list of problems with an AI result (empty list = valid)."""
    if not isinstance(result, PredictionResult):
        return ["adapter did not return a PredictionResult"]
    problems = []
    if result.prediction not in ALLOWED_PREDICTIONS:
        problems.append(f"unknown prediction label '{result.prediction}'")
    if not 0.0 <= result.no_show_probability <= 1.0:
        problems.append("probability outside 0..1")
    if not 0.5 <= result.confidence <= 1.0:
        problems.append("confidence outside 0.5..1")
    if not result.model_version:
        problems.append("missing model version")
    return problems
