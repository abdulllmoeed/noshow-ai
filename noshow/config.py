"""Settings for OpenEMR Smart Outreach.

Clinic-level settings live in OpenEMR's `globals` table (keys designed in
Assignment 2, e.g. noshow_budget_pct) so an administrator changes them from the
Outreach Configuration screen. Deployment-level settings (which predictor,
model file, database path, time-out) come from environment variables or a
git-ignored .env file. No secret is stored in code or in the repository.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

GLOBAL_DEFAULTS = {
    "noshow_budget_pct": "20",
    "noshow_horizon_days": "3",
    "noshow_review_margin": "0.01",  # A2 had 0.05; see Assignment 3 report 6.3
    "noshow_predictor": "gb",
    "noshow_list_ready_time": "08:30",
    "noshow_retention_days": "90",
    "noshow_min_history": "5000",
}


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    predictor: str
    model_path: Path
    registry_path: Path
    db_path: Path
    log_path: Path
    timeout_seconds: float
    breaker_failures: int
    breaker_cooldown_seconds: float
    budget_pct: float
    horizon_days: int
    review_margin: float
    retention_days: int
    min_history: int

    def with_globals(self, values: dict) -> "Settings":
        """Overlay the clinic settings read from the globals table."""
        return replace(
            self,
            predictor=values.get("noshow_predictor", self.predictor),
            budget_pct=float(values.get("noshow_budget_pct", self.budget_pct)),
            horizon_days=int(values.get("noshow_horizon_days", self.horizon_days)),
            review_margin=float(values.get("noshow_review_margin", self.review_margin)),
            retention_days=int(values.get("noshow_retention_days", self.retention_days)),
            min_history=int(values.get("noshow_min_history", self.min_history)),
        )


def load_settings() -> Settings:
    env = os.getenv
    return Settings(
        predictor=env("NOSHOW_PREDICTOR", GLOBAL_DEFAULTS["noshow_predictor"]),
        model_path=Path(env("NOSHOW_MODEL_PATH", BASE_DIR / "models/gb-2026-12.joblib")),
        registry_path=Path(env("NOSHOW_REGISTRY_PATH", BASE_DIR / "models/registry.json")),
        db_path=Path(env("NOSHOW_DB_PATH", BASE_DIR / "data/openemr_sim.db")),
        log_path=Path(env("NOSHOW_LOG_PATH", BASE_DIR / "logs/noshow.log")),
        timeout_seconds=float(env("NOSHOW_TIMEOUT", "2.0")),
        breaker_failures=int(env("NOSHOW_BREAKER_FAILURES", "3")),
        breaker_cooldown_seconds=float(env("NOSHOW_BREAKER_COOLDOWN", "300")),
        budget_pct=float(GLOBAL_DEFAULTS["noshow_budget_pct"]),
        horizon_days=int(GLOBAL_DEFAULTS["noshow_horizon_days"]),
        review_margin=float(GLOBAL_DEFAULTS["noshow_review_margin"]),
        retention_days=int(GLOBAL_DEFAULTS["noshow_retention_days"]),
        min_history=int(GLOBAL_DEFAULTS["noshow_min_history"]),
    )
