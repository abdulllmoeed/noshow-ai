    def _predict(self, vectors, live):
        """Return (scores, fallback_reason). Never raises."""
        if not vectors:
            return [], ""
        if self._not_enough_history():
            return self._rule_scores(vectors), "not_enough_history"
        if live.predictor == "rule":
            return self._rule_scores(vectors), "rule_only_setting"
        if not self.breaker.allow():
            return self._rule_scores(vectors), "circuit_open"

        start = time.perf_counter()
        future = self._pool.submit(self.predictor.predict_many, vectors)
        try:
            scores = future.result(timeout=self.settings.timeout_seconds)
        except FutureTimeout:
            future.cancel()
            return self._fail(vectors, "timeout")
        except AIComponentError as exc:
            return self._fail(vectors, f"ai_error: {exc}")
        except Exception as exc:  # an adapter we did not write may raise anything
            return self._fail(vectors, f"ai_error: {type(exc).__name__}")
        self.last_latency_ms = (time.perf_counter() - start) * 1000 / len(vectors)

        bad = [i for i, s in enumerate(scores)
               if not isinstance(s, RiskScore) or not valid_probability(s.probability)]
        if bad:
            fixed = list(scores)
            for i in bad:
                fixed[i] = self.rule.predict(vectors[i])
            self.breaker.failure("invalid_output")
            log_event(self.logger, logging.WARNING, event="invalid_output",
                      pc_eids=[vectors[i].pc_eid for i in bad])
            return fixed, "invalid_output"
        self.breaker.success()
        return scores, ""
