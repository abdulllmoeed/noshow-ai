"""One complete real operation, from a front-desk request to a stored result.

usage: python scripts/demo_run.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai.factory import build_predictor  # noqa: E402
from app.data.repository import Repository  # noqa: E402
from app.services.logging_setup import get_ai_logger  # noqa: E402
from app.services.prediction_service import PredictionService  # noqa: E402
from config.settings import load_settings  # noqa: E402


def main():
    settings = load_settings()
    repo = Repository(settings.db_path)
    repo.add_patient(501, "Test", "Patient", "0300-1234567", "F", 23, 0)
    repo.add_appointment(9001, 501, 7, "2026-12-21", "16:30")

    request = {
        "appointment_id": 9001,
        "patient_id": 501,
        "age": 23,
        "lead_time_days": 40,
        "prior_appointments": 6,
        "prior_no_shows": 3,
        "sms_opt_in": 0,
        "day_of_week": 0,
        "appt_hour": 16,
        "patient_name": "Test Patient",
        "phone": "0300-1234567",
    }
    print("REQUEST (as typed at the front desk):")
    print(json.dumps(request, indent=2))

    service = PredictionService(
        settings, build_predictor(settings), repo, get_ai_logger(settings.log_path)
    )
    result = service.predict(
        request, overbooks_in_slot=repo.overbooks_in_slot(7, "2026-12-21", "16:30")
    )
    print("\nRESULT:")
    print(json.dumps(result, indent=2))
    print("\nSTORED ROW in ai_prediction:")
    print(json.dumps(repo.get_prediction(result["prediction_id"]), indent=2))
    print("\nLAST LOG LINES:")
    print("".join(Path(settings.log_path).read_text().splitlines(True)[-2:]))


if __name__ == "__main__":
    main()
