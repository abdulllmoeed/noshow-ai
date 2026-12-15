"""ScoringService: appointment-saved hook and nightly re-score.

Flow for one appointment (Assignment 2, Section 3.4, steps 4-5):
  FeatureBuilder -> RiskPredictor (time limit + circuit breaker)
  -> output check -> rule-v1 fallback if needed -> OutreachPolicy for the
  whole day -> noshow_risk_score rows -> JSON log line.

Booking never waits for this: in OpenEMR it runs from the
'appointment.saved' event after InsertEvent() has committed.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import date, timedelta

from noshow.ai.predictor import AIComponentError, RiskScore
from noshow.ai.rule_predictor import RulePredictor
from noshow.features.feature_builder import FeatureBuilder, FeatureError
from noshow.rules.outreach_policy import Item, OutreachPolicy, valid_probability
from noshow.rules.reason_codes import reason_codes
from noshow.services.circuit_breaker import CircuitBreaker
from noshow.services.logging_setup import log_event

RESCORE_DAYS = 7


class ScoringService:
    def __init__(self, settings, reader, store, predictor, logger, breaker=None):
        self.settings = settings
        self.reader = reader
        self.store = store
        self.predictor = predictor  # may be None if the model could not be loaded
        self.rule = RulePredictor()
        self.logger = logger
        self.features = FeatureBuilder(reader)
        self.breaker = breaker or CircuitBreaker(
            settings.breaker_failures, settings.breaker_cooldown_seconds
        )
        self._pool = ThreadPoolExecutor(max_workers=4)
        self.last_latency_ms = 0.0
        self._cache = {}  # pc_eid -> FeatureVector (history only uses earlier days)
        if predictor is None:
            self.breaker.force_open("model could not be loaded")

    @property
    def live(self):
        """Clinic settings are re-read from `globals` on every run, so a change on
        the Outreach Configuration screen (e.g. switch to Rule only) applies at once."""
        return self.settings.with_globals(self.reader.globals())

    # ------------------------------------------------------------ public API
    def score_appointment(self, pc_eid: int) -> dict:
        """ON_SAVE: score one new or changed appointment, then re-rank its day."""
        appt = self.reader.appointment_with_patient(pc_eid)
        day = appt["pc_eventDate"] if appt else None
        run = self._run("ON_SAVE")
        result = self._score_days([day] if day else [], run, only=pc_eid)
        if appt is None:
            result["errors"].append({"pc_eid": pc_eid, "code": "E_NOT_FOUND"})
        self._finish(run, result)
        return result

    def nightly_rescore(self, today: date) -> dict:
        days = [(today + timedelta(days=i)).isoformat() for i in range(RESCORE_DAYS)]
        run = self._run("NIGHTLY")
        result = self._score_days(days, run)
        self._finish(run, result)
        return result

    def mode(self) -> dict:
        """What the worklist banner needs to know."""
        if self._not_enough_history():
            return {"mode": "EMPTY", "detail": self._history_progress()}
        if self.live.predictor == "rule":
            return {"mode": "RULE_ONLY", "detail": "set by administrator"}
        if self.breaker.state == "open":
            return {"mode": "FALLBACK", "detail": self.breaker.last_error}
        return {
            "mode": "MODEL",
            "detail": self.predictor.version(),
            "lifecycle": getattr(self.predictor, "lifecycle", "ACTIVE"),
        }

    # ------------------------------------------------------------ internals
    def _run(self, run_type):
        label = self.predictor.version() if self.predictor else "rule-v1"
        version_id = self.store.model_version_id(label) or self.store.model_version_id("rule-v1")
        return {"run_id": self.store.start_run(run_type, version_id), "type": run_type}

    def _finish(self, run, result):
        self.store.finish_run(
            run["run_id"],
            result["scored"],
            result["fallback"],
            len(result["errors"]),
            [e["code"] for e in result["errors"]],
        )

    def _score_days(self, days, run, only=None):
        result = {
            "run_id": run["run_id"],
            "scored": 0,
            "fallback": 0,
            "errors": [],
            "decisions": [],
        }
        live = self.live
        policy = OutreachPolicy(
            live.budget_pct, live.review_margin, rank_rule=RulePredictor.rank_key
        )
        for day in days:
            ids = self.reader.active_appointment_ids(day, day)
            consent = self.reader.day_consent(day)
            vectors = self._vectors(ids, run, result, rebuild=only)
            current = {}
            if only is None:
                to_score, kept = vectors, []
            else:
                # D-06: on save, score ONLY the saved appointment; the rest of the
                # day keeps its stored score and is just re-ranked.
                stored, current = self._stored_scores(
                    [v.pc_eid for v in vectors if v.pc_eid != only]
                )
                to_score = [v for v in vectors if v.pc_eid == only or v.pc_eid not in stored]
                kept = [(v, stored[v.pc_eid]) for v in vectors if v.pc_eid in stored]
            scores, reason = self._predict(to_score, live)
            pairs = list(zip(to_score, scores)) + kept
            items = [self._item(v, sc, consent[v.pc_eid]) for v, sc in pairs]
            fresh = {v.pc_eid for v in to_score}
            # kept rows only get a new band, so their reasons are not recomputed
            decisions = policy.decide_day(
                items, lambda v: reason_codes(v) if v.pc_eid in fresh else []
            )
            self._store_day(decisions, run, reason, fresh, current, result, live)
        return result

    def _vectors(self, ids, run, result, rebuild=None):
        vectors = []
        for pc_eid in ids:
            vector = None if pc_eid == rebuild else self._cache.get(pc_eid)
            if vector is None:
                try:
                    vector = self.features.build(pc_eid)
                except FeatureError as exc:
                    result["errors"].append({"pc_eid": pc_eid, "code": exc.code})
                    log_event(
                        self.logger,
                        logging.WARNING,
                        event="feature_error",
                        run_id=run["run_id"],
                        pc_eid=pc_eid,
                        code=exc.code,
                    )
                    continue
                self._cache[pc_eid] = vector
            vectors.append(vector)
        return vectors

    def _stored_scores(self, pc_eids):
        labels = {m["model_version_id"]: m["version_label"] for m in self.store.model_versions()}
        out, rows = {}, {}
        for row in self.store.current_scores(pc_eids):
            source = row["source"]
            rows[row["pc_eid"]] = row
            out[row["pc_eid"]] = RiskScore(
                row["probability"],
                source == "RULE",
                source,
                labels.get(row["model_version_id"], "rule-v1"),
            )
        return out, rows

    def _item(self, vector, score, hipaa_voice):
        if hipaa_voice != "YES":
            return Item(vector, score, False, "EXCLUDED_NO_VOICE_CONSENT")
        return Item(vector, score, True)

    def _predict(self, vectors, live):
        """Return (scores, fallback_reason). Never raises."""
        if not vectors:
            return [], ""
        skip = self._reason_to_skip_model(live)
        if skip:
            return self._rule_scores(vectors), skip
        scores, failure = self._call_model(vectors)
        if failure:
            return self._fail(vectors, failure)
        return self._replace_invalid(vectors, scores)

    def _reason_to_skip_model(self, live):
        """Deterministic reasons not to call the model at all (or None)."""
        if self._not_enough_history():
            return "not_enough_history"
        if live.predictor == "rule":
            return "rule_only_setting"
        if not self.breaker.allow():
            return "circuit_open"
        return None

    def _call_model(self, vectors):
        """Run the model under the time limit. Returns (scores, failure_reason)."""
        start = time.perf_counter()
        future = self._pool.submit(self.predictor.predict_many, vectors)
        try:
            scores = future.result(timeout=self.settings.timeout_seconds)
        except FutureTimeout:
            future.cancel()
            return None, "timeout"
        except AIComponentError as exc:
            return None, f"ai_error: {exc}"
        except Exception as exc:  # an adapter we did not write may raise anything
            return None, f"ai_error: {type(exc).__name__}"
        self.last_latency_ms = (time.perf_counter() - start) * 1000 / len(vectors)
        return scores, None

    def _replace_invalid(self, vectors, scores):
        """Output validation: any unusable score is replaced by rule-v1 for that row."""
        bad = [
            i
            for i, s in enumerate(scores)
            if not isinstance(s, RiskScore) or not valid_probability(s.probability)
        ]
        if not bad:
            self.breaker.success()
            return scores, ""
        fixed = list(scores)
        for i in bad:
            fixed[i] = self.rule.predict(vectors[i])
        self.breaker.failure("invalid_output")
        log_event(
            self.logger,
            logging.WARNING,
            event="invalid_output",
            pc_eids=[vectors[i].pc_eid for i in bad],
        )
        return fixed, "invalid_output"

    def _fail(self, vectors, reason):
        self.breaker.failure(reason)
        log_event(
            self.logger,
            logging.WARNING,
            event="model_failure",
            reason=reason,
            breaker=self.breaker.state,
        )
        return self._rule_scores(vectors), reason

    def _rule_scores(self, vectors):
        return [self.rule.predict(v) for v in vectors]

    def _store_day(self, decisions, run, reason, fresh, current, result, live):
        moved = []
        for d in decisions:
            if d.pc_eid not in fresh:  # kept score: only its place on the list changes
                row = current[d.pc_eid]
                if (row["risk_band"], row["needs_review"]) != (d.risk_band, int(d.needs_review)):
                    moved.append((d.risk_band, int(d.needs_review), row["score_id"]))
                continue
            version_id = self.store.model_version_id(d.model_version)
            score_id = self.store.save_score(
                d.pc_eid, version_id, run["run_id"], vars(d), live.retention_days
            )
            fallback = d.source == "RULE" and reason not in ("", "rule_only_setting")
            result["scored"] += 1
            result["fallback"] += int(fallback)
            result["decisions"].append({**vars(d), "score_id": score_id})
            log_event(
                self.logger,
                logging.WARNING if fallback else logging.INFO,
                event="score",
                run_id=run["run_id"],
                pc_eid=d.pc_eid,
                source=d.source,
                probability=d.probability,
                band=d.risk_band,
                needs_review=d.needs_review,
                model_version=d.model_version,
                fallback_reason=reason or None,
                latency_ms=round(self.last_latency_ms, 3) if d.source == "MODEL" else None,
            )
        if moved:
            self.store.update_bands(moved)

    def _not_enough_history(self):
        return self.reader.finished_appointment_count() < self.live.min_history

    def _history_progress(self):
        return {"have": self.reader.finished_appointment_count(), "need": self.live.min_history}
