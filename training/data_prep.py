"""Load the Kaggle "Medical Appointment No Shows" file and build the training table.

Same cleaning and feature rules as our Assignment 1 experiment:
  * drop rows with a negative age and rows booked after the appointment day
  * label = 1 when No-show == "Yes"
  * patient history (previous appointments / no-shows) is counted only from
    appointment DAYS before the current one, so the model never sees the future

Two feature sets are produced:
  FULL_FEATURES   - the 14 used in Assignment 1 (includes clinical flags, SMS_received)
  DEPLOY_FEATURES - only what OpenEMR stores and requirement AI-03 allows
                    (no clinical flags, no welfare flag, no sex - see A2 plan)
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data/raw/noshowappointments-kagglev2-may-2016.csv"
EXPECTED_MD5 = "cc55525de6e2b615aeba50095e8aaa95"  # pragma: allowlist secret (checksum)

DEPLOY_FEATURES = [
    "lead_days",
    "age",
    "booking_hour",
    "weekday",
    "facility_id",
    "prior_appts",
    "prior_noshows",
]
FULL_FEATURES = DEPLOY_FEATURES + [
    "sex_m",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "sms_received",
]
CATEGORICAL = ["facility_id"]

TRAIN_END = "2016-05-24"  # Assignment 1 temporal split
TEST_START = "2016-05-25"


def file_md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()  # nosec - checksum only


def load(path: Path = RAW) -> pd.DataFrame:
    raw = pd.read_csv(path)
    df = pd.DataFrame(
        {
            "patient_key": raw["PatientId"].astype("int64"),
            "appointment_id": raw["AppointmentID"].astype("int64"),
            "booked_at": pd.to_datetime(raw["ScheduledDay"]).dt.tz_localize(None),
            "appt_day": pd.to_datetime(raw["AppointmentDay"]).dt.tz_localize(None),
            "age": raw["Age"].astype(int),
            "sex_m": (raw["Gender"] == "M").astype(int),
            "neighbourhood": raw["Neighbourhood"],
            "scholarship": raw["Scholarship"],
            "hypertension": raw["Hipertension"],
            "diabetes": raw["Diabetes"],
            "alcoholism": raw["Alcoholism"],
            "handicap": (raw["Handcap"] > 0).astype(int),
            "sms_received": raw["SMS_received"],
            "no_show": (raw["No-show"] == "Yes").astype(int),
        }
    )
    df["lead_days"] = (df.appt_day - df.booked_at.dt.normalize()).dt.days
    before = len(df)
    df = df[(df.age >= 0) & (df.lead_days >= 0)].copy()
    df.attrs["removed_rows"] = before - len(df)

    df["booking_hour"] = df.booked_at.dt.hour
    df["weekday"] = df.appt_day.dt.weekday
    # neighbourhood plays the role of OpenEMR's pc_facility
    names = sorted(df.neighbourhood.unique())
    df["facility_id"] = df.neighbourhood.map({n: i for i, n in enumerate(names)})

    df = df.sort_values(["patient_key", "appt_day", "appointment_id"]).reset_index(drop=True)
    df["prior_appts"], df["prior_noshows"] = _history(df)
    return df.sort_values(["appt_day", "appointment_id"]).reset_index(drop=True)


def _history(df: pd.DataFrame):
    """Counts from strictly earlier appointment days of the same patient."""
    day_stats = (
        df.groupby(["patient_key", "appt_day"])
        .agg(n=("no_show", "size"), ns=("no_show", "sum"))
        .groupby(level=0)
        .cumsum()
    )
    # shift by one day-group so the current day is not included
    prev = day_stats.groupby(level=0).shift(1).fillna(0)
    key = pd.MultiIndex.from_arrays([df.patient_key, df.appt_day])
    prev = prev.reindex(key)
    return prev["n"].to_numpy(dtype=int), prev["ns"].to_numpy(dtype=int)


def temporal_split(df: pd.DataFrame):
    train = df[df.appt_day <= TRAIN_END]
    test = df[df.appt_day >= TEST_START]
    return train, test


def age_band(age) -> np.ndarray:
    return pd.cut(
        np.asarray(age), [-1, 17, 39, 64, 200], labels=["0-17", "18-39", "40-64", "65+"]
    ).astype(str)
