"""Build the OpenEMR simulation database from the public no-show dataset.

The simulated clock is the morning of 2016-05-25 (first day of the held-out
period). Appointments before that day get their real final status
('@' attended, '?' no-show); appointments from that day on are still in the
future and have status '-'. Their true outcome is NOT written to the database;
it is kept in data/ground_truth.csv for the evaluation only.

Fields the public dataset does not have are filled in and labelled as such:
patient names ("Patient <pid>"), DOB (1 January of the birth year implied by
age), start time, provider, and voice consent (assumed 'YES').

usage: python -m scripts.load_openemr_sim [--db data/openemr_sim.db]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from noshow.config import GLOBAL_DEFAULTS, load_settings
from noshow.data.repository import NoShowStore, create_database
from training.data_prep import TEST_START, load

ROOT = Path(__file__).resolve().parent.parent
SIM_TODAY = TEST_START


def infer_dobs(df):
    """A DOB that reproduces the dataset's age on EVERY appointment of the patient.

    Defect D-04: the first version used 1 January of (year - age at first visit),
    which is wrong for patients who had a birthday between two visits (103 of
    3,909 appointments on 2016-05-25 got an age one year too low). If a
    patient's age goes up from a to a+1, the birthday is put on the first day
    the dataset shows a+1, so both earlier and later ages come out right.
    """
    dobs = {}
    for key, g in df.groupby("patient_key"):
        g = g.sort_values("appt_day")
        older = g[g.age > g.age.iloc[0]]
        if older.empty:
            dobs[key] = f"{g.appt_day.iloc[0].year - g.age.iloc[0]:04d}-01-01"
        else:
            first = older.iloc[0]
            day = first.appt_day
            dobs[key] = f"{day.year - first.age:04d}-{day.month:02d}-{day.day:02d}"
    return dobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(load_settings().db_path))
    args = ap.parse_args()
    db = Path(args.db)
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    create_database(db)

    df = load()
    raw = pd.read_csv(
        ROOT / "data/raw/noshowappointments-kagglev2-may-2016.csv",
        usecols=["AppointmentID", "Neighbourhood"],
    )
    names = dict(zip(raw.AppointmentID, raw.Neighbourhood))
    pids = {k: i + 1 for i, k in enumerate(sorted(df.patient_key.unique()))}

    import sqlite3

    conn = sqlite3.connect(db)
    patients = df.sort_values("appt_day").groupby("patient_key").first().reset_index()
    dobs = infer_dobs(df)
    conn.executemany(
        "INSERT INTO patient_data (pid, fname, lname, DOB, sex, hipaa_voice) "
        "VALUES (?,?,?,?,?, 'YES')",
        [
            (
                pids[r.patient_key],
                "Patient",
                str(pids[r.patient_key]),
                dobs[r.patient_key],
                "M" if r.sex_m else "F",
            )
            for r in patients.itertuples()
        ],
    )
    facilities = df.drop_duplicates("facility_id")
    conn.executemany(
        "INSERT INTO facility (id, name) VALUES (?,?)",
        [(int(r.facility_id), names[r.appointment_id]) for r in facilities.itertuples()],
    )
    rows = []
    for r in df.itertuples():
        future = r.appt_day.strftime("%Y-%m-%d") >= SIM_TODAY
        status = "-" if future else ("?" if r.no_show else "@")
        start = f"{8 + (r.appointment_id % 9):02d}:{(r.appointment_id % 4) * 15:02d}"
        rows.append(
            (
                int(r.appointment_id),
                str(pids[r.patient_key]),
                "1",
                5,
                int(r.facility_id),
                r.appt_day.strftime("%Y-%m-%d"),
                start,
                r.booked_at.isoformat(sep=" "),
                status,
            )
        )
    conn.executemany(
        "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_aid, pc_catid, "
        "pc_facility, pc_eventDate, pc_startTime, pc_time, pc_apptstatus) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.executemany(
        "INSERT INTO users (id, username, fname, lname, acl_role) VALUES (?,?,?,?,?)",
        [
            (1, "dr_rana", "Rana", "Provider", "provider"),
            (2, "frontdesk1", "Sana", "Reception", "front_desk"),
            (3, "admin", "Clinic", "Admin", "admin"),
            (4, "billing1", "Bilal", "Billing", "billing"),
        ],
    )
    conn.executemany(
        "INSERT INTO list_options (list_id, option_id, title) VALUES (?,?,?)",
        [
            ("noshow_outcome", k, t)
            for k, t in [
                ("CONFIRMED", "Reached: confirmed"),
                ("CALLBACK", "Reached: wants a call back"),
                ("CANCELLED", "Reached: cancelled"),
                ("NO_ANSWER", "No answer"),
            ]
        ]
        + [
            ("noshow_dismiss_reason", k, k.title())
            for k in ("ALREADY_CONFIRMED", "RELIABLE", "DUPLICATE", "OTHER")
        ],
    )
    conn.executemany(
        "INSERT INTO globals (gl_name, gl_index, gl_value) VALUES (?,0,?)",
        list(GLOBAL_DEFAULTS.items()),
    )
    conn.commit()
    conn.close()

    store = NoShowStore(db)
    for entry in json.loads((ROOT / "models/registry.json").read_text()):
        store.register_model(entry)
    store.close()

    truth = df[df.appt_day >= SIM_TODAY][["appointment_id", "appt_day", "no_show"]]
    truth.to_csv(ROOT / "data/ground_truth.csv", index=False)
    print(
        f"patients={len(pids)} appointments={len(rows)} "
        f"future={sum(r[-1] == '-' for r in rows)} db={db}"
    )


if __name__ == "__main__":
    main()
