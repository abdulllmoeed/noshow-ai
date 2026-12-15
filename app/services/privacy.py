"""Keep personal data away from the model and out of the logs."""

import logging
import re

from app.ai.interface import FEATURES

SENSITIVE_KEYS = {"patient_name", "phone", "cnic", "diagnosis", "note", "patient_id"}

_PATTERNS = [
    (re.compile(r"\b\d{5}-\d{7}-\d\b"), "[CNIC]"),  # Pakistani CNIC
    (re.compile(r"(\+92|0)3\d{2}[- ]?\d{7}"), "[PHONE]"),
    (re.compile(r"(?i)(api[_-]?key|bearer|token|password)\s*[=:]?\s*\S+"), "[SECRET]"),
]


def features_for_model(clean_request: dict) -> dict:
    """Allow-list: only the model features leave this function."""
    return {name: clean_request[name] for name in FEATURES}


def removed_fields(clean_request: dict) -> list:
    return sorted(k for k, v in clean_request.items() if k in SENSITIVE_KEYS and v)


def mask(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFilter(logging.Filter):
    """Last line of defence: scrub anything that slipped into a log message."""

    def filter(self, record):
        record.msg = mask(str(record.msg))
        return True
