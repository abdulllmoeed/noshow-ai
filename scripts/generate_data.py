"""Generate a synthetic appointment dataset shaped like OpenEMR data.

Why synthetic: we have no permission to use real patient records, and the
OpenEMR demo database has too few appointments to evaluate a model. The
generator is seeded, so anyone running it gets exactly the same file.

The "true" no-show behaviour below is our own assumption, loosely based on
effects reported in the no-show literature (lead time, past no-shows,
reminders, age). It is NOT real clinic data and results must be read that way.

usage: python scripts/generate_data.py --rows 30000 --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.gamma(4.0, 10.0, rows), 1, 95).astype(int)
    lead = np.clip(rng.exponential(12.0, rows), 0, 180).astype(int)
    prior = rng.poisson(6.0, rows)
    # every patient has a hidden personal tendency to miss appointments
    tendency = rng.beta(1.5, 8.0, rows)
    prior_ns = rng.binomial(prior, tendency)
    sms = rng.binomial(1, 0.6, rows)
    dow = rng.integers(0, 6, rows)  # Mon..Sat
    hour = rng.integers(8, 18, rows)

    logit = (
        0.9 * np.log(tendency / (1 - tendency))
        + 0.03 * np.minimum(lead, 60)
        - 0.55 * sms
        + 0.45 * ((age >= 15) & (age <= 30))
        - 0.35 * (age >= 65)
        + 0.20 * (dow == 0)
        + 0.25 * (hour >= 16)
        + 0.4
    )
    p_true = 1 / (1 + np.exp(-logit))
    no_show = rng.binomial(1, p_true)

    return pd.DataFrame(
        {
            "appointment_id": np.arange(1, rows + 1),
            "patient_id": rng.integers(1, rows // 3, rows),
            "age": age,
            "lead_time_days": lead,
            "prior_appointments": prior,
            "prior_no_shows": prior_ns,
            "sms_opt_in": sms,
            "day_of_week": dow,
            "appt_hour": hour,
            "no_show": no_show,
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/appointments.csv")
    args = parser.parse_args()
    df = generate(args.rows, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}; no-show rate = {df.no_show.mean():.3f}")


if __name__ == "__main__":
    main()
