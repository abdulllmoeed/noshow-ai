import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai.mock_adapter import MockNoShowPredictor  # noqa: E402
from app.data.repository import Repository  # noqa: E402
from app.services.logging_setup import get_ai_logger  # noqa: E402
from app.services.prediction_service import PredictionService  # noqa: E402
from config.settings import load_settings  # noqa: E402

THRESHOLD = 0.70


@pytest.fixture
def valid_request():
    return {
        "appointment_id": 101,
        "patient_id": 7,
        "age": 34,
        "lead_time_days": 10,
        "prior_appointments": 5,
        "prior_no_shows": 1,
        "sms_opt_in": 1,
        "day_of_week": 2,
        "appt_hour": 11,
    }


@pytest.fixture
def settings(tmp_path):
    base = load_settings()
    return replace(
        base,
        ai_enabled=True,
        confidence_threshold=THRESHOLD,
        ai_timeout_seconds=0.5,
        db_path=tmp_path / "test.db",
        log_path=tmp_path / "ai.log",
        remote_api_key="",
    )


@pytest.fixture
def make_service(settings):
    made = []

    def _make(predictor=None, **overrides):
        s = replace(settings, **overrides)
        if predictor is None:
            predictor = MockNoShowPredictor()
        repo = Repository(s.db_path)
        made.append(repo)
        return PredictionService(s, predictor, repo, get_ai_logger(s.log_path))

    yield _make
    for repo in made:
        repo.close()


def read_log(service):
    for h in service.logger.handlers:
        h.flush()
    return Path(service.settings.log_path).read_text(encoding="utf-8")
