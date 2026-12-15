"""JSON-lines log for every scoring decision, plus a scrubbing filter.

Logged per decision: run id, pc_eid (an appointment number, not a person),
source, probability, band, model version, latency, fallback reason.
Never logged: names, phone numbers, DOB, CNIC, notes. The filter below is a
second line of defence in case one slips into a message.
"""

import json
import logging
import re
from pathlib import Path

_PATTERNS = [
    (re.compile(r"\b\d{5}-\d{7}-\d\b"), "[CNIC]"),
    (re.compile(r"(\+92|\b0)3\d{2}[- ]?\d{7}\b"), "[PHONE]"),
    (re.compile(r"(?i)(password|passwd|secret|token|api[_-]?key)\s*[=:]\s*\S+"), "[SECRET]"),
]


def scrub(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class ScrubFilter(logging.Filter):
    def filter(self, record):
        record.msg = scrub(str(record.msg))
        return True


def get_logger(log_path) -> logging.Logger:
    name = f"noshow.{Path(log_path).resolve()}"
    logger = logging.getLogger(name)
    if not logger.handlers:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        handler.addFilter(ScrubFilter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(logger, level, **fields):
    logger.log(level, json.dumps(fields, default=str, sort_keys=True))
