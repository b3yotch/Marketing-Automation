"""Rate limiter, backoff and the Groq integration. The limiter and retry loop run in VIRTUAL
time (fake clock + fake sleep), so nothing here sleeps for real except the in-flight test and
the llm tests (tiny delays). What these cannot show: how Groq/Tavily actually count tokens or
reset their windows - the numbers in settings are the published ones, not measured."""
import asyncio
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, ROOT)
os.environ.update({"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk", "LANGFUSE_BASE_URL": "http://127.0.0.1:9"})
from app.core import rate_limit as rl  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def run(coro):
    return asyncio.run(coro)


def limiter(clock, **kw):
    return rl.Limiter("k", clock=clock, **kw)


# ------------------------------------------------------------------ sliding window
def test_requests_per_minute_waits_for_the_oldest_to_expire():
    c = Clock()
    lim = limiter(c, rpm=3)
    waits = [lim.reserve()[0] for _ in range(7)]
    assert waits == [0, 0, 0, 60, 60, 60, 120]               # 4th..6th ride the first minute's expiry, 7th the next


def test_any_sixty_second_window_stays_within_the_limit():
    rng = random.Random(7)
    c = Clock()
    lim = limiter(c, tpm=1000, max_wait_s=10_000)
    admitted = []                                             # (admission time, cost)
    for _ in range(300):
        c.t += rng.random() * 8
        cost = rng.randint(1, 400)
        wait, _ = lim.reserve(cost)
        admitted.append((c.t + wait, cost))
    times = sorted(admitted)
    for i, (t0, _) in enumerate(times):
        in_window = sum(cost for t, cost in times if t0 <= t < t0 + 60)
        assert in_window <= 1000, (t0, in_window)


def test_an_idle_limiter_admits_a_big_call_at_once_then_paces_the_next():
    c = Clock()
    lim = limiter(c, tpm=8000)
    assert lim.reserve(4500)[0] == 0                          # a token bucket would have delayed this
    assert lim.reserve(4500)[0] == 60                         # 9000 > 8000 in one minute: wait for the first to expire


def test_settling_to_the_real_usage_returns_the_over_reservation():
    c = Clock()
    lim = limiter(c, tpm=8000)
    _, res = lim.reserve(4500)
    res.settle(1000)                                          # the call actually used 1000
    assert lim.reserve(4500)[0] == 0
    _, res2 = lim.reserve(4500)                               # 1000 + 4500 + 4500 > 8000
    assert res2.waited_s == 60


def test_a_call_larger_than_the_limit_runs_when_the_window_is_empty_and_blocks_the_next():
    c = Clock()
    lim = limiter(c, tpm=1000)
    assert lim.reserve(5000)[0] == 0
    assert lim.reserve(10)[0] == 60


def test_a_429_penalty_holds_every_caller_off():
    c = Clock()
    lim = limiter(c, rpm=100)
    lim.penalize(30)
    assert lim.reserve()[0] == 30
    c.t += 31
    assert lim.reserve()[0] == 0


def test_a_wait_longer_than_the_cap_is_refused_and_books_nothing():
    c = Clock()
    lim = limiter(c, rpm=1, max_wait_s=30)
    assert lim.reserve()[0] == 0
    with pytest.raises(rl.RateLimited) as e:
        lim.reserve()                                         # would have to wait 60s > 30s
    assert e.value.retry_after_s == 60
    c.t += 60
    assert lim.reserve()[0] == 0                              # the refused attempt did not eat capacity
    lim.penalize(500)
    with pytest.raises(rl.RateLimited):
        lim.reserve()                                         # a long penalty (a daily quota) fails fast


def test_cancelling_a_waiter_releases_its_capacity():
    c = Clock()
    lim = limiter(c, rpm=1)
    lim.reserve()

    async def go():
        async def cancelled_sleep(_):
            raise asyncio.CancelledError
        with pytest.raises(asyncio.CancelledError):
            await lim.acquire(sleep=cancelled_sleep)
        c.t += 60
        return lim.reserve()[0]

    assert run(go()) == 0


def test_limiters_are_shared_per_key():
    rl.reset_limiters()
    a = rl.get_limiter("groq:m1", rpm=10)
    assert rl.get_limiter("groq:m1", rpm=99) is a and rl.get_limiter("groq:m2", rpm=10) is not a
    rl.reset_limiters()


# ------------------------------------------------------------------ backoff
P = rl.RetryPolicy(max_attempts=4, base_s=2.0, cap_s=30.0, jitter=0.5, max_wait_s=90.0)


def test_backoff_doubles_is_capped_and_jittered():
    lo = [rl.backoff_delay(n, P, rng=lambda: 0.0) for n in range(6)]
    hi = [rl.backoff_delay(n, P, rng=lambda: 1.0) for n in range(6)]
    assert hi == [2, 4, 8, 16, 30, 30] and lo == [1, 2, 4, 8, 15, 15]


def test_retry_after_is_a_floor_with_a_little_jitter():
    assert rl.backoff_delay(0, P, retry_after=20, rng=lambda: 0.0) == 20
    assert rl.backoff_delay(0, P, retry_after=20, rng=lambda: 1.0) == 21        # +10% of 20 s, capped at 1 s
    assert rl.backoff_delay(3, P, retry_after=1, rng=lambda: 1.0) > 16 - 0.01    # the schedule still wins when it is longer


class Boom(Exception):
    def __init__(self, status, retry_after=None):
        super().__init__(f"http {status}")
        self.status_code = status
        self.response = SimpleNamespace(status_code=status, headers={} if retry_after is None else {"retry-after": str(retry_after)})


def harness(outcomes, *, lim=None, policy=P, tokens=0):
    """Run call_with_backoff over scripted outcomes (an exception, or a value) in virtual time."""
    c = Clock()
    lim = lim if lim is not None else limiter(c, rpm=1000)
    slept, calls, retries = [], [], []

    async def sleep(s):
        slept.append(s)
        c.t += s

    async def op():
        calls.append(1)
        o = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if isinstance(o, BaseException):
            raise o
        return o

    async def go():
        return await rl.call_with_backoff(op, limiter=lim, policy=policy, classify=rl.classify_http_error, tokens=tokens,
                                          sleep=sleep, rng=lambda: 0.0, on_retry=lambda *a: retries.append(a))

    return go, slept, calls, retries, lim


def test_success_first_try_sleeps_never():
    go, slept, calls, _, _ = harness(["ok"])
    value, stats, _ = run(go())
    assert (value, stats.attempts, stats.retries, slept) == ("ok", 1, 0, [])


def test_429s_honour_retry_after_then_succeed_and_penalise_the_key():
    go, slept, calls, retries, lim = harness([Boom(429, 12), Boom(429, 12), "ok"])
    value, stats, _ = run(go())
    assert value == "ok" and len(calls) == 3 and stats.rate_limit_retries == 2 and stats.retries == 2
    assert all(s >= 12 for s in slept) and stats.backoff_ms >= 24000
    assert [r[0] for r in retries] == ["rate_limit", "rate_limit"] and [r[2] for r in retries] == [1, 2]
    assert stats.last_retry_after_s == 12 and stats.reasons[0].startswith("rate_limit")


def test_a_429_blocks_other_callers_for_the_same_key():
    c = Clock()
    lim = limiter(c, rpm=1000)
    seen = []
    go, slept, calls, retries, _ = harness([Boom(429, 10), "ok"], lim=lim)

    # at the instant the caller is told to back off, anyone else asking for this key must wait too

    async def run_it():
        async def sleep(s):
            slept.append(s)
            c.t += s

        async def op():
            calls.append(1)
            if len(calls) == 1:
                raise Boom(429, 10)
            return "ok"

        def on_retry(kind, delay, attempt):
            seen.append((delay, lim.reserve()[0]))

        return await rl.call_with_backoff(op, limiter=lim, policy=P, classify=rl.classify_http_error,
                                          sleep=sleep, rng=lambda: 0.0, on_retry=on_retry)

    value, stats, _ = run(run_it())
    delay, other_callers_wait = seen[0]
    assert value == "ok" and delay == 10 and other_callers_wait == pytest.approx(10)


def test_transient_errors_retry_on_the_backoff_schedule_without_penalising():
    go, slept, calls, retries, lim = harness([Boom(503), Boom(500), "ok"])
    value, stats, _ = run(go())
    assert value == "ok" and slept == [1.0, 2.0] and stats.rate_limit_retries == 0 and lim.reserve()[0] == 0


def test_a_fatal_error_is_raised_at_once_unchanged():
    err = Boom(400)
    go, slept, calls, _, _ = harness([err, "never"])
    with pytest.raises(Boom) as e:
        run(go())
    assert e.value is err and len(calls) == 1 and slept == []


def test_exhausting_the_attempts_raises_with_the_stats():
    go, slept, calls, _, _ = harness([Boom(429, 1)])
    with pytest.raises(rl.RetriesExhausted) as e:
        run(go())
    assert e.value.kind == "rate_limit" and e.value.stats.attempts == 4 and len(calls) == 4 and len(slept) == 3
    assert isinstance(e.value.last, Boom)


def test_a_retry_after_beyond_the_cap_fails_fast_and_keeps_failing_fast():
    go, slept, calls, _, lim = harness([Boom(429, 3600)])            # a daily quota
    with pytest.raises(rl.RetriesExhausted) as e:
        run(go())
    assert slept == [] and len(calls) == 1 and e.value.retry_after_s == 3600     # never slept an hour
    with pytest.raises(rl.RetriesExhausted):
        run(go())                                                    # same key: refused without sending anything
    assert len(calls) == 1


def test_cancellation_is_never_retried():
    go, slept, calls, _, _ = harness([asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        run(go())
    assert len(calls) == 1 and slept == []


def test_no_limiter_still_retries():
    c = Clock()
    slept = []

    async def sleep(s):
        slept.append(s)

    n = [0]

    async def op():
        n[0] += 1
        if n[0] < 3:
            raise Boom(503)
        return "ok"

    value, stats, res = run(rl.call_with_backoff(op, limiter=None, policy=P, classify=rl.classify_http_error, sleep=sleep, rng=lambda: 0.0))
    assert value == "ok" and res is None and slept == [1.0, 2.0]


def test_in_flight_cap_is_respected():
    lim = rl.Limiter("cap", max_in_flight=2)
    state = {"now": 0, "max": 0}

    async def op():
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return 1

    async def go():
        await asyncio.gather(*[rl.call_with_backoff(op, limiter=lim, policy=P, classify=rl.classify_http_error) for _ in range(8)])

    run(go())
    assert state["max"] == 2


@pytest.mark.parametrize("exc,expected", [
    (Boom(429, 5), ("rate_limit", 5.0)), (Boom(503), ("transient", None)), (Boom(408), ("transient", None)),
    (Boom(400), ("fatal", None)), (Boom(401), ("fatal", None)), (ConnectionError("x"), ("transient", None)),
    (TimeoutError(), ("transient", None)), (ValueError("bug"), ("fatal", None))])
def test_generic_http_classification(exc, expected):
    assert rl.classify_http_error(exc) == expected