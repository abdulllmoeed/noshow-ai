"""FeatureBuilder: appointment id -> clean, anonymised FeatureVector.

Reads only the columns listed in Assignment 2, Table 3.1. Names, phone
numbers, addresses and free-text comments are never read. Patient history is
counted only from appointments on EARLIER days with a final status, so the
model never sees information from the future.
"""

from dataclasses import astuple, dataclass, fields
from datetime import date, datetime

FEATURE_ORDER = [
    "lead_days",
    "age",
    "booking_hour",
    "weekday",
    "facility_id",
    "prior_appts",
    "prior_noshows",
]

ATTENDED = ("@", "~", ">")
NO_SHOW = "?"
FINAL_STATUSES = ATTENDED + (NO_SHOW,)
CANCELLED = ("x", "%")

LIMITS = {
    "lead_days": (0, 365),
    "age": (0, 120),
    "booking_hour": (0, 23),
    "weekday": (0, 6),
    "facility_id": (0, 10_000),
    "prior_appts": (0, 5_000),
    "prior_noshows": (0, 5_000),
}


class FeatureError(ValueError):
    """Input is incomplete or impossible. `code` is stored in the job log."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class FeatureVector:
    pc_eid: int
    lead_days: int
    age: int
    booking_hour: int
    weekday: int
    facility_id: int
    prior_appts: int
    prior_noshows: int

    def as_row(self) -> list:
        return list(astuple(self))[1:]  # everything except pc_eid

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _whole_number(name, value):
    if isinstance(value, bool) or value is None:
        raise FeatureError("E_TYPE", f"{name} must be a whole number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise FeatureError("E_TYPE", f"{name} must be a whole number")


def validate_vector(raw: dict) -> FeatureVector:
    """Second validation layer: also used when data reaches the service directly."""
    if not isinstance(raw, dict):
        raise FeatureError("E_FORMAT", "input must be an object")
    missing = [k for k in ["pc_eid"] + FEATURE_ORDER if raw.get(k) in (None, "")]
    if missing:
        raise FeatureError("E_MISSING", "missing " + ", ".join(missing))
    clean = {k: _whole_number(k, raw[k]) for k in ["pc_eid"] + FEATURE_ORDER}
    for name, (low, high) in LIMITS.items():
        if not low <= clean[name] <= high:
            raise FeatureError("E_RANGE", f"{name} must be between {low} and {high}")
    if clean["prior_noshows"] > clean["prior_appts"]:
        raise FeatureError("E_RANGE", "prior_noshows cannot exceed prior_appts")
    return FeatureVector(**clean)


def _age_on(dob: str, day: date) -> int:
    born = date.fromisoformat(dob)
    return day.year - born.year - ((day.month, day.day) < (born.month, born.day))


class FeatureBuilder:
    def __init__(self, reader):
        self.reader = reader  # read-only OpenEMR connection

    def build(self, pc_eid: int) -> FeatureVector:
        appt = self.reader.appointment_with_patient(pc_eid)
        if appt is None:
            raise FeatureError("E_NOT_FOUND", f"appointment {pc_eid} does not exist")
        if not appt["DOB"]:
            raise FeatureError("E_NO_DOB", "patient has no date of birth")
        day = date.fromisoformat(appt["pc_eventDate"])
        booked = datetime.fromisoformat(appt["pc_time"])
        prior, noshows = self.reader.history(appt["pc_pid"], appt["pc_eventDate"])
        return validate_vector(
            {
                "pc_eid": pc_eid,
                "lead_days": (day - booked.date()).days,
                "age": _age_on(appt["DOB"], day),
                "booking_hour": booked.hour,
                "weekday": day.weekday(),
                "facility_id": appt["pc_facility"],
                "prior_appts": prior,
                "prior_noshows": noshows,
            }
        )
