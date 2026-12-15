# noshow-ai — AI no-show risk prototype for the OpenEMR appointment workflow

CSE325 Software Construction and Development, Assignment 3 (COMSATS Islamabad).
Group: Abdul Moeed (FA23-BSE-004), Abdul Ahad (FA23-BSE-002).

The prototype predicts how likely a patient is to miss an appointment. Clinic
rules then decide which reminder to send and whether the slot may be double-booked.
The front desk's existing points checklist stays in place as the fallback.

## Folder structure

```
app/ai/          AI component: interface + sklearn, remote and mock adapters, factory
app/rules/       deterministic code: input/output validation, business rules, baseline checklist
app/data/        data access (SQLite copy of the OpenEMR tables + new AI tables)
app/services/    orchestration (prediction_service), privacy filter, JSON logging
app/web/         small Flask UI / JSON API
config/          settings read from environment variables / .env (never committed)
scripts/         generate_data.py, train_model.py, demo_run.py
eval/            evaluate.py and saved results
tests/           pytest suite, one test per test-case ID (TC-01 ... TC-39)
```

## Setup (Python 3.13)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # optional; defaults work offline
python scripts/generate_data.py --rows 30000 --seed 42   # data/appointments.csv
python scripts/train_model.py --seed 42                  # models/noshow_lr.joblib
```

## Run

```bash
python scripts/demo_run.py                    # one full operation, prints result + log lines
python -m app.web.app                         # UI on http://127.0.0.1:5000
python -m pytest -v --cov=app                 # full test suite with coverage
python eval/evaluate.py --seed 42 --repeat-seeds 42 43 44 45 46
flake8 app config scripts eval tests && black --check .
```

Switch provider without touching code: `NOSHOW_AI_PROVIDER=mock` (or `remote`).
Turn the AI off completely: `NOSHOW_AI_ENABLED=false`.

## Data

`data/appointments.csv` is **synthetic** (seeded generator). No real patient data is used.
