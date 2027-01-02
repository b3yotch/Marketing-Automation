"""
Client-side rate limiting and explicit retry/backoff for external APIs (Groq, Tavily).

Why this exists
---------------
Agents 2 and 3 call Groq (and Agent 2 calls Tavily) from several products at once. Without
this layer a rate limit is handled by accident: the Groq SDK silently retries twice with a
short backoff, and then any failure is wrapped as a generic LLMExtractionError, which the
nodes treat as "try the fallback model" - so a burst of 429s quietly downgrades a product to
the smaller model. This module makes the policy explicit and visible:

  1. A SLIDING-WINDOW LIMITER per key (e.g. "groq:openai/gpt-oss-120b") that spaces calls so
     the provider's per-minute requests (RPM) and tokens (TPM) limits are not hit in the
     first place. A sliding window is used rather than a token bucket because the limits are
     "N per minute": a bucket either delays the first call of an idle limiter or lets two
     windows' worth through back to back, and a window does neither. Concurrent callers are
     served in reservation order and every caller shares one view of the budget.
  2. EXPLICIT RETRY WITH JITTERED EXPONENTIAL BACKOFF. A 429 honours the server's
     Retry-After as a floor; connection errors, timeouts and 5xx retry on the backoff
     schedule; anything else (a 400, a bad key) fails immediately because retrying cannot
     help. The jitter stops concurrent callers that were limited together from retrying in
     lockstep.
  3. A 429 PENALISES THE WHOLE KEY. The caller that got the 429 sleeps, but so does everyone
     else asking for that key - they would only collect more 429s otherwise.
  4. FAIL FAST ON A LONG WINDOW. A daily quota can come back with a Retry-After of hours.
     Sleeping that long is never right, so any wait beyond `max_wait_s` raises immediately
     (no request is sent), the key stays penalised so other callers fail fast too, and the
     caller can fall back to another model, which has its own quota.

Everything is loop-agnostic and thread-safe (plain threading lock, no asyncio primitive held
across an await), `clock`, `sleep` and `rng` are injectable so the tests run in virtual time.

What is NOT verified (see Observability.md): the exact way each provider counts tokens
against TPM (we reserve an estimate and settle to the reported usage afterwards), and
whether a provider's window is fixed or sliding - a sliding window is safe for both.
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, TypeVar

log = logging.getLogger("rate_limit")

T = TypeVar("T")
Kind = Literal["rate_limit", "transient", "fatal"]


class RateLimited(Exception):
    """The limiter would have to make the caller wait longer than `max_wait_s` (a quota or
    penalty window), so it refuses instead. Nothing was sent."""

    def __init__(self, key: str, retry_after_s: float):
        super().__init__(f"{key}: rate limited for another {retry_after_s:.0f}s (longer than the wait cap)")
        self.key = key
        self.retry_after_s = retry_after_s


# ---------------------------------------------------------------------------
# Sliding-window limiter
# ---------------------------------------------------------------------------


class _Window:
    """At most `limit` units in any `window_s` seconds. Admissions are RESERVED: a caller
    that has to wait gets a future-dated entry, so later callers queue behind it."""

    def __init__(self, limit: float, window_s: float = 60.0):
        self.limit = limit
        self.window_s = window_s
        self._times: list[float] = []     # sorted admission times
        self._entries: list[list] = []    # parallel: [time, cost] (same objects as in _times order)

    def _purge(self, now: float) -> None:
        cut = 0
        while cut < len(self._entries) and self._entries[cut][0] + self.window_s <= now:
            cut += 1
        if cut:
            del self._entries[:cut]
            del self._times[:cut]

    def reserve(self, cost: float, now: float) -> tuple[float, list | None]:
        """Returns (seconds to wait, the entry to settle/cancel later)."""
        if self.limit <= 0 or cost <= 0:
            return 0.0, None
        self._purge(now)
        total = sum(e[1] for e in self._entries)
        wait = 0.0
        if total + cost > self.limit:
            need, freed = total + cost - self.limit, 0.0
            for t, c in self._entries:                       # oldest first: wait for enough of them to expire
                freed += c
                wait = max(0.0, t + self.window_s - now)
                if freed >= need:
                    break
        entry = [now + wait, cost]
        i = bisect.bisect_right(self._times, entry[0])
        self._times.insert(i, entry[0])
        self._entries.insert(i, entry)
        return wait, entry

    def settle(self, entry: list | None, actual: float) -> None:
        if entry is not None:
            entry[1] = max(0.0, actual)

    def cancel(self, entry: list | None) -> None:
        if entry is None:
            return
        for i, e in enumerate(self._entries):
            if e is entry:
                del self._entries[i]
                del self._times[i]
                return


@dataclass
class Reservation:
    """What one acquire() took. `settle(actual_tokens)` replaces the estimate with the
    provider-reported usage once the call has finished."""

    waited_s: float = 0.0
    _limiter: "Limiter | None" = None
    _req: list | None = None
    _tok: list | None = None

    def settle(self, actual_tokens: float | None) -> None:
        if self._limiter is not None and actual_tokens is not None:
            self._limiter._settle(self._tok, actual_tokens)


class Limiter:
    """RPM + TPM windows, a penalty window, and an optional in-flight cap for one key."""

    def __init__(
        self,
        key: str,
        *,
        rpm: float = 0,
        tpm: float = 0,
        max_wait_s: float = 120.0,
        max_in_flight: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.key = key
        self.max_wait_s = max_wait_s
        self._clock = clock
        self._lock = threading.Lock()
        self._req = _Window(rpm)
        self._tok = _Window(tpm)
        self._blocked_until = 0.0
        self._max_in_flight = max_in_flight
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    # -- admission --------------------------------------------------------------------
    def reserve(self, tokens: float = 0) -> tuple[float, Reservation]:
        """Synchronous half of acquire(): decide how long to wait and book the capacity.
        Raises RateLimited (booking nothing) if that wait would exceed max_wait_s."""
        with self._lock:
            now = self._clock()
            blocked = max(0.0, self._blocked_until - now)
            if blocked > self.max_wait_s:
                raise RateLimited(self.key, blocked)
            w_req, e_req = self._req.reserve(1, now)
            w_tok, e_tok = self._tok.reserve(tokens, now)
            wait = max(blocked, w_req, w_tok)
            if wait > self.max_wait_s:
                self._req.cancel(e_req)
                self._tok.cancel(e_tok)
                raise RateLimited(self.key, wait)
            return wait, Reservation(waited_s=wait, _limiter=self, _req=e_req, _tok=e_tok)

    async def acquire(self, tokens: float = 0, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> Reservation:
        wait, res = self.reserve(tokens)
        if wait > 0:
            try:
                await sleep(wait)
            except BaseException:                      # cancelled while waiting: give the capacity back
                with self._lock:
                    self._req.cancel(res._req)
                    self._tok.cancel(res._tok)
                raise
        return res

    def _settle(self, tok_entry: list | None, actual: float) -> None:
        with self._lock:
            self._tok.settle(tok_entry, actual)

    # -- penalty -----------------------------------------------------------------------
    def penalize(self, seconds: float) -> None:
        """A 429 says this key is over its limit for `seconds`: hold everyone off."""
        with self._lock:
            self._blocked_until = max(self._blocked_until, self._clock() + max(0.0, seconds))

    # -- in-flight cap -----------------------------------------------------------------
    def slot(self) -> "_Slot":
        return _Slot(self)

    def _semaphore(self) -> asyncio.Semaphore | None:
        if self._max_in_flight <= 0:
            return None
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:   # asyncio primitives bind to one loop
            self._sem, self._sem_loop = asyncio.Semaphore(self._max_in_flight), loop
        return self._sem


class _Slot:
    def __init__(self, limiter: Limiter):
        self._limiter = limiter
        self._sem: asyncio.Semaphore | None = None

    async def __aenter__(self) -> None:
        self._sem = self._limiter._semaphore()
        if self._sem is not None:
            await self._sem.acquire()

    async def __aexit__(self, *exc) -> None:
        if self._sem is not None:
            self._sem.release()


_registry: dict[str, Limiter] = {}
_registry_lock = threading.Lock()


def get_limiter(key: str, *, rpm: float = 0, tpm: float = 0, max_wait_s: float = 120.0, max_in_flight: int = 0) -> Limiter:
    """The process-wide limiter for `key`, created on first use with the given limits (later
    calls reuse it, so every product shares one budget per key)."""
    with _registry_lock:
        lim = _registry.get(key)
        if lim is None:
            lim = _registry[key] = Limiter(key, rpm=rpm, tpm=tpm, max_wait_s=max_wait_s, max_in_flight=max_in_flight)
        return lim


def reset_limiters() -> None:
    """Forget all limiters (tests; or after changing limits in settings)."""
    with _registry_lock:
        _registry.clear()


# ---------------------------------------------------------------------------
# Backoff and the retrying call
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4        # total tries, including the first
    base_s: float = 2.0          # first backoff; doubles each retry
    cap_s: float = 30.0          # exponential growth stops here
    jitter: float = 0.5          # each delay is drawn from [d*(1-jitter), d]
    max_wait_s: float = 90.0     # never sleep longer than this on one retry; longer -> give up now


def backoff_delay(attempt: int, policy: RetryPolicy, *, retry_after: float | None = None, rng: Callable[[], float] = random.random) -> float:
    """Seconds to wait before retry number `attempt + 1` (attempt is 0-based). The server's
    Retry-After is a floor, with up to 10% (max 1 s) extra jitter so callers that were
    limited together do not wake in the same instant."""
    exp = min(policy.cap_s, policy.base_s * (2 ** attempt))
    delay = exp * (1 - policy.jitter + policy.jitter * rng())
    if retry_after is not None:
        delay = max(delay, retry_after + rng() * min(1.0, 0.1 * retry_after))
    return delay


@dataclass
class CallStats:
    attempts: int = 0
    retries: int = 0
    rate_limit_retries: int = 0
    limiter_wait_ms: int = 0       # time spent waiting for our own limiter (proactive)
    backoff_ms: int = 0            # time spent sleeping after a failed attempt (reactive)
    reasons: list[str] = field(default_factory=list)
    last_retry_after_s: float | None = None

    def as_metadata(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "attempts": self.attempts,
            "retries": self.retries,
            "limiter_wait_ms": self.limiter_wait_ms,
            "backoff_ms": self.backoff_ms,
        }
        if self.rate_limit_retries:
            out["rate_limit_retries"] = self.rate_limit_retries
        if self.last_retry_after_s is not None:
            out["retry_after_s"] = self.last_retry_after_s
        if self.reasons:
            out["retry_reasons"] = self.reasons[-5:]
        return out


class RetriesExhausted(Exception):
    """The call kept failing with a retryable error (or the wait would exceed the cap).
    `last` is the final underlying exception, `kind` how it was classified."""

    def __init__(self, last: BaseException, kind: Kind, stats: CallStats, retry_after_s: float | None = None):
        super().__init__(f"gave up after {stats.attempts} attempt(s): {last}")
        self.last = last
        self.kind = kind
        self.stats = stats
        self.retry_after_s = retry_after_s


async def call_with_backoff(
    op: Callable[[], Awaitable[T]],
    *,
    limiter: Limiter | None,
    policy: RetryPolicy,
    classify: Callable[[BaseException], tuple[Kind, float | None]],
    tokens: float = 0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
    on_retry: Callable[[Kind, float, int], None] | None = None,
) -> tuple[T, CallStats, Reservation | None]:
    """
    Run `op` (one API request) under the limiter and the retry policy.

    Returns (result, stats, reservation); the caller settles the reservation with the
    provider-reported token usage. A "fatal" error is re-raised unchanged (no retry); a
    retryable error that outlives the policy raises RetriesExhausted. `on_retry(kind,
    delay_s, attempt)` is called before each backoff sleep (used for logging/metrics).
    """
    stats = CallStats()
    for attempt in range(policy.max_attempts):
        reservation: Reservation | None = None
        if limiter is not None:
            try:
                reservation = await limiter.acquire(tokens, sleep=sleep)
            except RateLimited as rl:
                raise RetriesExhausted(rl, "rate_limit", stats, rl.retry_after_s) from rl
            stats.limiter_wait_ms += int(reservation.waited_s * 1000)
        stats.attempts += 1
        try:
            if limiter is not None:
                async with limiter.slot():
                    result = await op()
            else:
                result = await op()
            return result, stats, reservation
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            kind, retry_after = classify(exc)
            if kind == "fatal":
                raise
            if retry_after is not None:
                stats.last_retry_after_s = retry_after
            delay = backoff_delay(attempt, policy, retry_after=retry_after, rng=rng)
            if kind == "rate_limit" and limiter is not None:
                limiter.penalize(delay)       # everyone asking for this key backs off, not just us
            out_of_attempts = attempt == policy.max_attempts - 1
            if out_of_attempts or delay > policy.max_wait_s:
                raise RetriesExhausted(exc, kind, stats, retry_after) from exc
            stats.retries += 1
            if kind == "rate_limit":
                stats.rate_limit_retries += 1
            stats.reasons.append(f"{kind}: {type(exc).__name__} -> waited {delay:.1f}s")
            if on_retry is not None:
                on_retry(kind, delay, attempt + 1)
            await sleep(delay)
            stats.backoff_ms += int(delay * 1000)
    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------
# Generic classification (HTTP-status based) for clients without their own exception types
# ---------------------------------------------------------------------------


def parse_retry_after(value: Any) -> float | None:
    """Retry-After as seconds. (The HTTP-date form is not used by Groq or Tavily.)"""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def retry_after_from_response(response: Any) -> float | None:
    headers = getattr(response, "headers", None) or {}
    try:
        return parse_retry_after(headers.get("retry-after") or headers.get("Retry-After"))
    except Exception:
        return None


def classify_http_error(exc: BaseException) -> tuple[Kind, float | None]:
    """429 -> rate_limit (with Retry-After); 408/409/5xx, timeouts and connection failures ->
    transient; everything else (400/401/403/404/422, programming errors) -> fatal. Works for
    exceptions carrying `.status_code` or `.response.status_code` (httpx, requests, the Groq
    SDK). A client with its own exception types (e.g. Tavily's SDK) needs a classifier that
    knows them - this is the fallback, not a promise about every library."""
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if isinstance(status, int):
        if status == 429:
            return "rate_limit", retry_after_from_response(response)
        if status in (408, 409) or status >= 500:
            return "transient", retry_after_from_response(response)
        return "fatal", None
    name = type(exc).__name__.lower()
    if isinstance(exc, (TimeoutError, ConnectionError, asyncio.TimeoutError)) or any(
        s in name for s in ("timeout", "connect", "connection")
    ):
        return "transient", None
    return "fatal", None