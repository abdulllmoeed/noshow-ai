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

        features = features_for_model(clean)
        source, reason, status = "ai", "", "applied"
        result = None
        if not self.settings.ai_enabled or self.predictor is None:
            source, reason = "baseline", "ai_disabled"
        elif clean["prior_appointments"] == 0:
            source, reason = "baseline", "no_history"
        else:
            stripped = removed_fields(clean)
            if stripped:
                log_event(
                    self.logger,
                    logging.INFO,
                    event="sensitive_fields_removed",
                    request_id=request_id,
                    fields=stripped,
                )
            with self._count_lock:
                busy = len(self._stuck) >= self._max_stuck
            if busy:
                # D-02: the model is hanging; don't queue more work behind it
                source, reason = "baseline", "ai_busy"
            else:
                future = self._pool.submit(self.predictor.predict, features)
                try:
                    result = future.result(timeout=self.settings.ai_timeout_seconds)
                except FutureTimeout:
                    if not future.cancel():  # already running: remember it
                        with self._count_lock:
                            self._stuck.add(future)
                        future.add_done_callback(self._release)
                    source, reason = "baseline", "timeout"
                except AIComponentError as exc:
                    source, reason = "baseline", f"ai_error: {exc}"
            if result is not None and source == "ai":
                problems = validate_output(result)
                if problems:
                    source, reason = "baseline", "invalid_output: " + "; ".join(problems)
                    status = "pending_review"
                    result = None

        if source == "ai":
            probability = result.no_show_probability
            prediction = result.prediction
            confidence = result.confidence
            version = result.model_version
            if confidence < self.settings.confidence_threshold:
                status, reason = "pending_review", "low_confidence"
        else:
            base = baseline_predict(features)
            probability = base["no_show_probability"]
            prediction = base["prediction"]
            confidence = None
            version = base["model_version"]

        rules = apply_rules(probability, clean["sms_opt_in"], overbooks_in_slot)
        record = {
            "request_id": request_id,
            "appointment_id": clean["appointment_id"],
            "source": source,
            "prediction": prediction,
            "probability": round(probability, 4),
            "confidence": None if confidence is None else round(confidence, 4),
            "model_version": version,
            "status": status,
            "reason": reason,
            **rules,
        }
        record["prediction_id"] = self.repo.save_prediction(record)
        record["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        level = logging.INFO if source == "ai" else logging.WARNING
        log_event(self.logger, level, event="prediction", **record)
        record["ok"] = True
        return record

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
