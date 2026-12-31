"""A small in-memory token-bucket rate limiter.

Each key (a hash of the API key, or the client IP when authentication is off) may make
``per_minute`` requests in a burst, then refills at ``per_minute / 60`` requests per second. It
protects the model-provider bill and the service from runaway clients. State is per process: with
several workers or replicas each enforces its own limit, so put a gateway limit in front of the
service when you need a strict global cap.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic, max_keys: int = 10_000):
        self.per_minute = per_minute
        self.rate = per_minute / 60.0
        self._clock = clock
        self._max_keys = max_keys
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_seen)
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)``. Consumes one token when allowed."""
        if self.per_minute <= 0:
            return True, 0.0
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.per_minute), now))
            tokens = min(float(self.per_minute), tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                if len(self._buckets) > self._max_keys:
                    self._evict(now)
                return True, 0.0
            self._buckets[key] = (tokens, now)
            return False, (1.0 - tokens) / self.rate

    def _evict(self, now: float) -> None:
        """Forget keys whose bucket has fully refilled: they behave exactly like new keys."""
        full = float(self.per_minute)
        for key, (tokens, last) in list(self._buckets.items()):
            if tokens + (now - last) * self.rate >= full:
                del self._buckets[key]
