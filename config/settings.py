"""Application settings.

Every value is read from environment variables (or a local .env file that is
git-ignored). Nothing secret is hard-coded here. Defaults are safe for a
local, offline run of the prototype.
"""

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Very small .env reader so we don't need an extra dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    ai_enabled: bool
    ai_provider: str
    model_path: Path
    confidence_threshold: float
    ai_timeout_seconds: float
    db_path: Path
    log_path: Path
    remote_api_url: str
    remote_api_key: str  # read from env only, never logged


def load_settings() -> Settings:
    """Build a fresh Settings object from the current environment."""
    return Settings(
        ai_enabled=_bool("NOSHOW_AI_ENABLED", True),
        ai_provider=os.getenv("NOSHOW_AI_PROVIDER", "sklearn"),
        model_path=Path(
            os.getenv("NOSHOW_MODEL_PATH", BASE_DIR / "models" / "noshow_lr.joblib")
        ),
        confidence_threshold=float(os.getenv("NOSHOW_CONFIDENCE_THRESHOLD", "0.70")),
        ai_timeout_seconds=float(os.getenv("NOSHOW_AI_TIMEOUT", "2.0")),
        db_path=Path(os.getenv("NOSHOW_DB_PATH", BASE_DIR / "data" / "clinic.db")),
        log_path=Path(os.getenv("NOSHOW_LOG_PATH", BASE_DIR / "logs" / "ai_calls.log")),
        remote_api_url=os.getenv("NOSHOW_REMOTE_URL", ""),
        remote_api_key=os.getenv("NOSHOW_REMOTE_API_KEY", ""),
    )
