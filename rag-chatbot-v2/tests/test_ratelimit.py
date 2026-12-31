from __future__ import annotations

import pytest

from enterprise_rag.ratelimit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_burst_is_allowed_then_requests_wait_for_the_refill():
    clock = Clock()
    limiter = RateLimiter(3, clock=clock)
    assert [limiter.check("a")[0] for _ in range(3)] == [True, True, True]
    allowed, retry_after = limiter.check("a")
    assert not allowed and retry_after == pytest.approx(20.0)  # 3 per minute = one token every 20 seconds
    clock.now += 20
    assert limiter.check("a")[0] is True
    assert limiter.check("a")[0] is False


def test_each_key_has_its_own_bucket():
    limiter = RateLimiter(1, clock=Clock())
    assert limiter.check("a")[0] and not limiter.check("a")[0]
    assert limiter.check("b")[0]


def test_a_limit_of_zero_disables_limiting():
    limiter = RateLimiter(0, clock=Clock())
    assert all(limiter.check("a") == (True, 0.0) for _ in range(1000))


def test_refilled_idle_keys_are_forgotten_when_the_table_is_full():
    clock = Clock()
    limiter = RateLimiter(2, clock=clock, max_keys=3)
    for key in "abcd":
        limiter.check(key)
    clock.now += 600  # everyone has fully refilled
    limiter.check("e")
    assert list(limiter._buckets) == ["e"]
