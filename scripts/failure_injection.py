"""Cause each failure scenario on purpose and print what the system did.

usage: python scripts/failure_injection.py
"""

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai.mock_adapter import MockNoShowPredictor  # noqa: E402
from app.ai.remote_adapter import RemoteNoShowPredictor  # noqa: E402
from app.ai.sklearn_adapter import SklearnNoShowPredictor  # noqa: E402
from app.data.repository import Repository  # noqa: E402
from app.services.logging_setup import get_ai_logger  # noqa: E402
from app.services.prediction_service import PredictionService  # noqa: E402
from config.settings import load_settings  # noqa: E402

REQUEST = {
    "appointment_id": 4401,
    "patient_id": 88,
    "age": 41,
    "lead_time_days": 9,
    "prior_appointments": 7,
    "prior_no_shows": 2,
    "sms_opt_in": 1,
    "day_of_week": 3,
    "appt_hour": 10,
}


def main():
    tmp = Path(tempfile.mkdtemp())
    base = replace(
        load_settings(), db_path=tmp / "fi.db", log_path=tmp / "fi.log", ai_timeout_seconds=0.5
    )
    repo = Repository(base.db_path)
    logger = get_ai_logger(base.log_path)
    real = SklearnNoShowPredictor(base.model_path)

    scenarios = [
        (
            "FI-1 model file missing / service down",
            MockNoShowPredictor(mode="unavailable"),
            REQUEST,
            base,
        ),
        (
            "FI-2 remote API unreachable (real socket error)",
            RemoteNoShowPredictor("http://127.0.0.1:9/predict", "dummy", 0.3),
            REQUEST,
            base,
        ),
        (
            "FI-3 response slower than the 0.5 s limit",
            MockNoShowPredictor(delay_seconds=2.0),
            REQUEST,
            base,
        ),
        (
            "FI-4 malformed input sent straight to the service",
            real,
            {"appointment_id": 4402, "age": "forty", "prior_no_shows": -1},
            base,
        ),
        (
            "FI-5 model returns an impossible value (p = 1.7)",
            MockNoShowPredictor(mode="rule_breaking"),
            REQUEST,
            base,
        ),
        ("FI-6 wrong API credentials", MockNoShowPredictor(mode="auth_error"), REQUEST, base),
        (
            "FI-7 personal data included in the request",
            real,
            dict(
                REQUEST, patient_name="Ayesha Malik", cnic="61101-1234567-8", phone="0333-1112223"
            ),
            base,
        ),
        ("FI-8 AI feature flag switched off", real, REQUEST, replace(base, ai_enabled=False)),
    ]
    for title, predictor, req, settings in scenarios:
        svc = PredictionService(settings, predictor, repo, logger)
        out = svc.predict(req)
        keep = (
            "ok",
            "source",
            "status",
            "reason",
            "risk_tier",
            "reminder_action",
            "latency_ms",
            "errors",
        )
        print(f"\n### {title}")
        print(json.dumps({k: out[k] for k in keep if k in out}))
    print("\n### log file (last 9 lines)")
    for h in logger.handlers:
        h.flush()
    for line in base.log_path.read_text().splitlines()[-9:]:
        print(line[:230])


if __name__ == "__main__":
    main()
