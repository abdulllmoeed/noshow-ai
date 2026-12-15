"""PredictorFactory: picks the predictor named in the noshow_predictor setting.

Only local predictors exist here. Requirement AI-03 (no patient data leaves
the server) is enforced by simply not having a remote option: asking for one
is an error, not a silent fallback.
"""

import json
from pathlib import Path

from noshow.ai.gb_predictor import GradientBoostingPredictor
from noshow.ai.mock_predictor import MockPredictor
from noshow.ai.predictor import AIComponentError
from noshow.ai.rule_predictor import RulePredictor

ALLOWED = ("gb", "rule", "mock")


def active_model_entry(registry_path):
    """Return the ACTIVE model, or a PILOT one (ranking only, no percentage shown)."""
    try:
        entries = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AIComponentError(f"model registry unreadable: {type(exc).__name__}") from exc
    active = [
        e
        for e in entries
        if e["lifecycle_status"] in ("ACTIVE", "PILOT") and e["algorithm"] != "rule"
    ]
    if not active:
        raise AIComponentError("no ACTIVE or PILOT model version in the registry")
    active.sort(key=lambda e: e["lifecycle_status"] != "ACTIVE")  # ACTIVE first
    return active[0]


def build_predictor(settings):
    name = settings.predictor.lower()
    if name not in ALLOWED:
        raise ValueError(f"predictor '{settings.predictor}' is not allowed (AI-03)")
    if name == "rule":
        return RulePredictor()
    if name == "mock":
        return MockPredictor()
    entry = active_model_entry(settings.registry_path)
    predictor = GradientBoostingPredictor(settings.model_path, entry["artifact_sha256"])
    predictor.lifecycle = entry["lifecycle_status"]
    return predictor
