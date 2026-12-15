# OpenEMR Smart Outreach — no-show risk prototype (CSE325 Assignment 3)

COMSATS University Islamabad · CSE325 Software Construction and Development
Abdul Moeed (FA23-BSE-004) · Abdul Ahad (FA23-BSE-002) · BSE 7A

This is the working prototype of the design from Assignments 1 and 2. It ranks
tomorrow's appointments by no-show risk so the front desk can spend a fixed
phone budget (20% of the day) on the patients most likely to miss. Booking,
reminders and status changes stay deterministic and untouched. If the model is
missing, slow or wrong, rule-v1 ("booked ≥ 7 days ahead OR missed before") takes over.

OpenEMR itself is PHP/MySQL. To keep the prototype reproducible on any laptop,
we simulate the OpenEMR tables we need in SQLite (same table and column names
as `sql/database.sql`) and run the module in Python, the language of the
model service in Assignment 1.

## Folder structure

```
noshow/ai/          RiskPredictor interface; GradientBoostingPredictor, RulePredictor (rule-v1),
                    MockPredictor; PredictorFactory               ← AI component
noshow/features/    FeatureBuilder + input validation (FeatureVector)
noshow/rules/       OutreachPolicy (budget, age-band quota, consent/cancel guards, review margin),
                    reason codes                                  ← deterministic business rules
noshow/data/        schema.sql, repository.py (read-only OpenEMR reader, AI store limited to
                    noshow_* tables, AppointmentService stand-in) ← data access
noshow/services/    ScoringService (hook + nightly job, time-out, circuit breaker),
                    WorklistService (worklist, call outcome, ACL), logging
noshow/web/         Flask: worklist, outcome, hook, config, monitoring
noshow/config.py    settings: env vars / .env (deployment) + OpenEMR `globals` (clinic)
training/           data_prep, train (+ deployment gate), policy_eval
eval/               evaluate.py and saved results
scripts/            get_data, load_openemr_sim, demo_run, failure_injection
tests/              pytest suite, test names carry the test-case IDs (tc01 … tc39)
```

## Setup (Python 3.13)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                       # optional, defaults work
python -m scripts.get_data          # downloads the Kaggle no-show CSV, checks MD5 cc55525d…
python -m training.train            # trains gb-2026-12, runs the gate, writes models/registry.json
python -m scripts.load_openemr_sim  # builds data/openemr_sim.db (clock = 2016-05-25)
```

## Run

```bash
python -m scripts.demo_run          # one full operation: booking → score → worklist → call
python -m scripts.failure_injection # causes every failure scenario and prints the result
python -m pytest -v --cov=noshow --cov=training
python -m eval.evaluate             # full evaluation → eval/results/evaluation.json
flake8 && black --check . && bandit -r noshow training
python -m noshow.web.app            # http://127.0.0.1:5000/worklist?day=2016-05-31  (header X-User: 2)
```

Switch provider without code changes: `NOSHOW_PREDICTOR=rule|gb|mock`, or the
`noshow_predictor` row in `globals` (Outreach Configuration screen).

## Data

Public "Medical Appointment No Shows" dataset (Kaggle, J. Hoppen, 110,527 appointments,
Vitória, Brazil, 2016). It is not committed. `scripts/get_data.py` downloads it and
verifies the checksum. Names, start times, provider and voice consent are filled in
by the loader and are not real data.
