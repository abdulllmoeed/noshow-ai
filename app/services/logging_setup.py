"""One JSON line per AI decision, written to logs/ai_calls.log."""

import json
import logging
from pathlib import Path

from app.services.privacy import RedactingFilter


def get_ai_logger(log_path) -> logging.Logger:
    logger = logging.getLogger(f"noshow.ai.{log_path}")
    if logger.handlers:
        return logger
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    handler.addFilter(RedactingFilter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def log_event(logger, level, **fields):
    logger.log(level, json.dumps(fields, default=str, sort_keys=True))
