"""Orchestrates one no-show prediction from request to stored result."""

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from app.ai.interface import AIComponentError
from app.rules.baseline import baseline_predict
from app.rules.business_rules import apply_rules
from app.rules.validation import ValidationError, validate_output, validate_request
from app.services.logging_setup import log_event
from app.services.privacy import features_for_model, removed_fields

REVIEW_ROLES = {"reviewer", "admin"}


class PredictionService:
    def __init__(self, settings, predictor, repo, logger):
        self.settings = settings
        self.predictor = predictor
        self.repo = repo
        self.logger = logger
        self._pool = ThreadPoolExecutor(max_workers=8)
        # calls that timed out but are still running inside the pool
        self._stuck = set()
        self._max_stuck = 4
        self._count_lock = threading.Lock()

    def predict(self, raw: dict, overbooks_in_slot: int = 0) -> dict:
        """Validate -> AI (or checklist) -> business rules -> store -> log."""
        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        try:
            clean = validate_request(raw)
        except ValidationError as exc:
            log_event(
                self.logger,
                logging.WARNING,
                event="rejected_input",
                request_id=request_id,
                errors=exc.errors,
            )
            return {"ok": False, "request_id": request_id, "errors": exc.errors}

        decision = self._decide(clean, request_id)
        rules = apply_rules(decision["probability"], clean["sms_opt_in"], overbooks_in_slot)
        record = {
            "request_id": request_id,
            "appointment_id": clean["appointment_id"],
            **decision,
            **rules,
        }
        record["prediction_id"] = self.repo.save_prediction(record)
        record["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        level = logging.INFO if record["source"] == "ai" else logging.WARNING
        log_event(self.logger, level, event="prediction", **record)
        record["ok"] = True
        return record

    def _decide(self, clean: dict, request_id: str) -> dict:
        """Return the AI decision, or the checklist decision with a reason."""
        features = features_for_model(clean)
        if not self.settings.ai_enabled or self.predictor is None:
            return self._baseline(features, "ai_disabled")
        if clean["prior_appointments"] == 0:
            return self._baseline(features, "no_history")

        stripped = removed_fields(clean)
        if stripped:
            log_event(
                self.logger,
                logging.INFO,
                event="sensitive_fields_removed",
                request_id=request_id,
                fields=stripped,
            )
        result, failure = self._call_ai(features)
        if failure:
            return self._baseline(features, failure)

        problems = validate_output(result)
        if problems:
            return self._baseline(
                features, "invalid_output: " + "; ".join(problems), status="pending_review"
            )
        low = result.confidence < self.settings.confidence_threshold
        return {
            "source": "ai",
            "prediction": result.prediction,
            "probability": round(result.no_show_probability, 4),
            "confidence": round(result.confidence, 4),
            "model_version": result.model_version,
            "status": "pending_review" if low else "applied",
            "reason": "low_confidence" if low else "",
        }

    def _call_ai(self, features: dict):
        """Run the model with a time limit. Returns (result, failure_reason)."""
        with self._count_lock:
            if len(self._stuck) >= self._max_stuck:
                # D-02: the model is hanging; don't queue more work behind it
                return None, "ai_busy"
        future = self._pool.submit(self.predictor.predict, features)
        try:
            return future.result(timeout=self.settings.ai_timeout_seconds), None
        except FutureTimeout:
            if not future.cancel():  # already running: remember it
                with self._count_lock:
                    self._stuck.add(future)
                future.add_done_callback(self._release)
            return None, "timeout"
        except AIComponentError as exc:
            return None, f"ai_error: {exc}"

    @staticmethod
    def _baseline(features: dict, reason: str, status: str = "applied") -> dict:
        base = baseline_predict(features)
        return {
            "source": "baseline",
            "prediction": base["prediction"],
            "probability": round(base["no_show_probability"], 4),
            "confidence": None,
            "model_version": base["model_version"],
            "status": status,
            "reason": reason,
        }

    def _release(self, future):
        with self._count_lock:
            self._stuck.discard(future)

    def review(self, prediction_id, user_id, role, decision, corrected_tier=None):
        """Human review of a stored prediction (accept / correct / reject)."""
        allowed = role in REVIEW_ROLES
        self.repo.audit(user_id, f"review:{prediction_id}:{decision}", allowed)
        if not allowed:
            log_event(
                self.logger,
                logging.WARNING,
                event="access_denied",
                user_id=user_id,
                action="review",
            )
            raise PermissionError("only reviewers or admins can review AI results")
        if decision not in {"accept", "correct", "reject"}:
            raise ValueError("decision must be accept, correct or reject")
        if decision == "correct" and corrected_tier not in {"low", "medium", "high"}:
            raise ValueError("a correction needs a tier: low, medium or high")
        self.repo.save_feedback(prediction_id, user_id, decision, corrected_tier)
        new_status = {"accept": "applied", "correct": "corrected", "reject": "rejected"}
        self.repo.set_status(prediction_id, new_status[decision])
        return self.repo.get_prediction(prediction_id)

    def read_logs(self, user_id, role):
        allowed = role in REVIEW_ROLES
        self.repo.audit(user_id, "read_ai_logs", allowed)
        if not allowed:
            raise PermissionError("only reviewers or admins can read AI logs")
        with open(self.settings.log_path, encoding="utf-8") as fh:
            return fh.read()
