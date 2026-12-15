"""Circuit breaker around the model (Assignment 1, failure scenario F2).

After `max_failures` failures in a row the circuit opens: the model is not
called at all and rule-v1 is used straight away. After `cooldown` seconds one
trial call is allowed (half-open); success closes the circuit again.
"""

import threading
import time


class CircuitBreaker:
    def __init__(self, max_failures=3, cooldown=300.0, clock=time.monotonic):
        self.max_failures = max_failures
        self.cooldown = cooldown
        self.clock = clock
        self.failures = 0
        self.opened_at = None
        self.last_error = ""
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state()

    def _state(self):
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.cooldown:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        with self._lock:
            return self._state() != "open"

    def success(self):
        with self._lock:
            self.failures, self.opened_at, self.last_error = 0, None, ""

    def failure(self, error: str):
        with self._lock:
            self.failures += 1
            self.last_error = error
            if self.failures >= self.max_failures or self._state() == "half_open":
                self.opened_at = self.clock()

    def force_open(self, error: str):
        with self._lock:
            self.failures, self.last_error = self.max_failures, error
            self.opened_at = self.clock()
