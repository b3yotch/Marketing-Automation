"""
GPU / VRAM management for a card that two unrelated runtimes share.

Ollama (Agents 1, guardrails, 5) and ComfyUI (Agents 4, 6) each keep their
weights resident after a job finishes - llm.py sets `keep_alive="30m"` on every
Ollama call, and ComfyUI caches checkpoints indefinitely. Neither knows the
other exists, so on a 6GB card the second runtime to load finds the first
one's weights still occupying VRAM and silently falls back to shared system RAM
(partial CPU offload / lowvram), which is far slower than a clean load - or
runs out of memory. This module makes the hand-over deterministic:

    lease("comfyui")  ->  if Ollama was the last provider: unload every Ollama model first
    lease("ollama")   ->  if ComfyUI was the last provider: ask ComfyUI to free its VRAM first

What a lease is
---------------
`async with gpu.lease("ollama", stage="research") as lease:` does three things:

1. takes the process-wide GPU slot (strict concurrency = 1: at most one lease is
   held at a time, whoever asks);
2. if the provider changed since the previous lease, evicts the OTHER provider's
   resident models (this is the only place eviction happens - never per call);
3. yields a `LeaseInfo` with the measurements the pipeline puts on the stage's
   trace: queue wait, whether a swap happened, what was evicted, and whole-card
   memory before and after the swap.

Provider affinity
-----------------
A naive FIFO lock would alternate providers whenever several products run
concurrently (`URL1 Ollama -> URL1 ComfyUI -> URL2 Ollama -> ...`), forcing a
multi-gigabyte reload on nearly every switch. `GPUScheduler` therefore serves
waiting stages of the *currently loaded* provider first, so a batch of products
finishes all of its Ollama work before the card is switched to ComfyUI once.
`gpu_max_affinity_streak` bounds that preference, so a continuous stream of
fast Ollama stages can never starve a waiting ComfyUI stage indefinitely.

Eviction is lazy: it happens only when the provider actually changes, or when
`flush_if_idle()` is called at the end of a run while the queue is empty. A
same-provider lease never unloads anything, which is what keeps a model warm
across the retry loop and across consecutive products.

Eviction is best-effort by design. Every call here catches its own failures and
logs a warning instead of raising: a failed eviction costs speed (the next load
may spill to RAM), never a pipeline run. Whether eviction actually freed memory
is visible in the trace (`gpu_mem_before_switch_mib` / `gpu_mem_after_switch_mib`).

Hardware profiles
-----------------
`settings.gpu_profile` names what the machine can do. `laptop_6gb` is exclusive:
the two runtimes cannot be resident together, so every provider change evicts.
`co_resident` is for a card big enough to hold both: leases still serialise the GPU
and record the provider, but nothing is evicted. This is the seam for scaling:
a bigger machine changes the profile, not the pipeline code. (Per-model VRAM
footprints are deliberately NOT guessed here - they should come from the
`gpu_mem_peak_mib` values recorded in real traces - so a capacity-aware profile
is a later step.)

What is NOT verified (see Observability.md): the exact effect of ComfyUI's /free
and Ollama's keep_alive=0 on ComfyUI 0.28.0 / your Ollama version. From memory of
their sources: Ollama unloads a model when a generate request carries
keep_alive=0 and no prompt; ComfyUI's /free sets flags that its prompt worker
handles as soon as the queue is idle (unload_models, free_memory). If a model
is not actually released the trace shows it.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable, Literal

import httpx

from app.core.config import settings
from app.core.priority import Priority

log = logging.getLogger("gpu_manager")

Provider = Literal["ollama", "comfyui"]


# ---------------------------------------------------------------------------
# Hardware profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUProfile:
    name: str
    # True: Ollama and ComfyUI models cannot be resident together, so a provider
    # change evicts the previous provider. False: leave both resident.
    exclusive: bool
    # Informational until footprints are measured from real traces.
    vram_mib: int | None = None


PROFILES: dict[str, GPUProfile] = {
    "laptop_6gb": GPUProfile("laptop_6gb", exclusive=True, vram_mib=6144),
    "co_resident": GPUProfile("co_resident", exclusive=False),
}


def get_profile(name: str) -> GPUProfile:
    profile = PROFILES.get(name)
    if profile is None:
        # Evicting is the safe direction, so an unknown name degrades to it.
        log.warning("Unknown gpu_profile %r (known: %s); using 'laptop_6gb'.", name, ", ".join(PROFILES))
        return PROFILES["laptop_6gb"]
    return profile


# ---------------------------------------------------------------------------
# Eviction helpers (best-effort: never raise)
# ---------------------------------------------------------------------------


def _log_failure(what: str, exc: Exception) -> None:
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        # Nothing is listening (or the local connect timed out), so nothing is
        # loaded there: not worth a warning.
        log.debug("%s: server not reachable (%s); nothing to evict.", what, exc)
    else:
        log.warning("%s failed (%s: %s); continuing without it.", what, type(exc).__name__, exc)


async def evict_ollama_model(name: str, client: httpx.AsyncClient | None = None) -> bool:
    """Unload one Ollama model now (a generate request with keep_alive=0 and no
    prompt). True when Ollama accepted it."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=settings.gpu_evict_timeout_seconds)
    try:
        resp = await client.post(
            f"{settings.ollama_host.rstrip('/')}/api/generate",
            json={"model": name, "keep_alive": 0},
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        _log_failure(f"Evicting Ollama model {name!r}", exc)
        return False
    finally:
        if own:
            await client.aclose()


async def evict_all_loaded_ollama_models() -> list[str]:
    """Unload every model Ollama currently holds in memory (`GET /api/ps`).
    Returns the names that were unloaded; one model failing does not stop the
    others."""
    unloaded: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=settings.gpu_evict_timeout_seconds) as client:
            try:
                resp = await client.get(f"{settings.ollama_host.rstrip('/')}/api/ps")
                resp.raise_for_status()
                models = resp.json().get("models", [])
            except Exception as exc:
                _log_failure("Listing loaded Ollama models", exc)
                return unloaded
            for m in models:
                name = m.get("name") or m.get("model")
                if name and await evict_ollama_model(name, client):
                    unloaded.append(name)
    except Exception as exc:  # client construction/close - belt and braces
        _log_failure("Evicting Ollama models", exc)
    return unloaded


async def free_comfyui_vram() -> bool:
    """Ask ComfyUI to unload its models and empty the CUDA cache (`POST /free`).
    ComfyUI applies it once its queue is idle, so call it between jobs. True
    when ComfyUI accepted the request."""
    try:
        async with httpx.AsyncClient(timeout=settings.gpu_evict_timeout_seconds) as client:
            resp = await client.post(
                f"{settings.comfyui_server.rstrip('/')}/free",
                json={"unload_models": True, "free_memory": True},
            )
            resp.raise_for_status()
            return True
    except Exception as exc:
        _log_failure("Freeing ComfyUI VRAM", exc)
        return False


def _default_mem_probe() -> int | None:
    """Whole-card used VRAM in MiB from nvidia-smi (None when unavailable)."""
    try:
        from observability import observability as obs

        row = obs.gpu_snapshot()
        used = (row or {}).get("memory.used")
        return int(used) if used is not None else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# The lease
# ---------------------------------------------------------------------------


@dataclass
class LeaseInfo:
    """What one lease did, for the stage's trace. `meta()` is {} for a lease
    that was skipped or not managed, so a checkpoint hit leaves no GPU keys."""

    provider: str | None = None
    stage: str | None = None
    managed: bool = False
    wait_ms: int = 0
    previous_provider: str | None = None
    swapped: bool = False
    evicted: list[str] = field(default_factory=list)
    switch_ms: int = 0
    mem_before_mib: int | None = None
    mem_after_mib: int | None = None
    profile: str | None = None
    priority: str | None = None
    affinity_streak: int = 0

    def meta(self) -> dict:
        if not self.managed:
            return {}
        out: dict = {
            "gpu_provider": self.provider,
            "gpu_profile": self.profile,
            "gpu_queue_wait_ms": self.wait_ms,
            "gpu_priority": self.priority,
            "vram_provider_swapped": self.swapped,
            # "none" = first lease in this process (what is resident is unknown); a literal
            # None would be dropped by the trace metadata filter and lose that distinction.
            "gpu_previous_provider": self.previous_provider or "none",
        }
        if self.swapped:
            out["gpu_evicted"] = self.evicted
            out["gpu_switch_ms"] = self.switch_ms
            if self.mem_before_mib is not None:
                out["gpu_mem_before_switch_mib"] = self.mem_before_mib
            if self.mem_after_mib is not None:
                out["gpu_mem_after_switch_mib"] = self.mem_after_mib
        return out


class _PriorityLock:
    """Mutual exclusion that hands the lock to the highest-priority waiter (lower number
    first), FIFO among equals. asyncio.Lock is plain FIFO; this is the same contract with
    an ordering. Ownership passes DIRECTLY from release() to the chosen waiter - the lock
    never becomes free in between, so a newcomer cannot barge past a queued stage."""

    def __init__(self) -> None:
        self._locked = False
        self._waiters: list[tuple[int, int, asyncio.Future]] = []   # (priority, arrival, future)
        self._arrivals = itertools.count()

    async def acquire(self, priority: int = int(Priority.NORMAL)) -> None:
        if not self._locked and not self._waiters:
            self._locked = True
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (int(priority), next(self._arrivals), fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                # release() had already handed us the lock when the cancel landed: we own it
                # but will never use it, so pass it on instead of leaking it.
                self.release()
            raise   # (an unfulfilled waiter's future is cancelled with the task; release() skips it)

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)   # stays locked: ownership moves to that waiter
                return
        self._locked = False


@dataclass
class _Waiter:
    """One task waiting for the GPU slot. `future` is resolved by the dispatcher
    exactly when this waiter is chosen, which is what makes ordering explicit
    instead of relying on the event loop's wake-up order."""

    provider: Provider
    seq: int
    future: asyncio.Future
    priority: int = int(Priority.NORMAL)
    granted: bool = False


EvictOllama = Callable[[], Awaitable[list[str]]]
EvictComfy = Callable[[], Awaitable[bool]]


class GPUScheduler:
    """Process-wide GPU slot plus provider-affinity ordering.

    State is mutated only in synchronous methods (no awaits inside them), so it
    is atomic with respect to other tasks on the same event loop; only the
    eviction step awaits. `asyncio` primitives are loop-bound, so all state is
    reset when a new event loop is used (tests, notebooks, repeated
    `asyncio.run()` calls).
    """

    def __init__(
        self,
        profile: GPUProfile | None = None,
        mem_probe: Callable[[], int | None] | None = None,
        max_affinity_streak: int | None = None,
        evict_ollama: EvictOllama | None = None,
        evict_comfyui: EvictComfy | None = None,
    ):
        self.profile = profile or get_profile(settings.gpu_profile)
        self._mem_probe = mem_probe or _default_mem_probe
        self._max_affinity_streak = max(
            1, max_affinity_streak if max_affinity_streak is not None else settings.gpu_max_affinity_streak
        )
        # Resolve the module-level helpers lazily, at eviction time, rather than
        # binding them here: tests (and future call sites) monkeypatch
        # `evict_all_loaded_ollama_models` / `free_comfyui_vram` after the manager
        # exists, and an explicit callable still wins.
        self._evict_ollama = evict_ollama
        self._evict_comfyui = evict_comfyui

        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_provider: Provider | None = None
        self._busy = False
        self._waiting: dict[str, int] = {"ollama": 0, "comfyui": 0}
        self._waiters: list[_Waiter] = []
        self._affinity_streak = 0
        self._seq = 0

    # -- read-only state (tests / diagnostics) ------------------------------
    @property
    def active_provider(self) -> Provider | None:
        return self._active_provider

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def waiting(self) -> dict[str, int]:
        return dict(self._waiting)

    @property
    def affinity_streak(self) -> int:
        return self._affinity_streak

    def _ensure_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is loop:
            return
        # A new loop means the previous one is gone; whatever it held is unknowable.
        self._loop = loop
        self._active_provider = None
        self._busy = False
        self._waiting = {"ollama": 0, "comfyui": 0}
        self._waiters.clear()
        self._affinity_streak = 0
        self._seq = 0

    # -- scheduling ---------------------------------------------------------
    def _pick_waiter(self) -> _Waiter | None:
        if self._busy or not self._waiters:
            return None

        # Priority is the primary ordering: the highest-priority waiting stage is
        # served first, and only waiters at that same level compete on provider
        # affinity / arrival order. No ageing - a batch is finite.
        top_priority = min(w.priority for w in self._waiters)
        candidates = [w for w in self._waiters if w.priority == top_priority]

        active = self._active_provider
        if active is None:
            # Nothing is known to be loaded: plain FIFO for the first lease.
            return min(candidates, key=lambda w: w.seq)

        same = [w for w in candidates if w.provider == active]
        other = [w for w in candidates if w.provider != active]

        # Affinity first: while the loaded provider has work, keep the model warm.
        # The streak cap is the starvation guard for the other provider.
        if same and (not other or self._affinity_streak < self._max_affinity_streak):
            return min(same, key=lambda w: w.seq)
        if other:
            return min(other, key=lambda w: w.seq)
        return min(same, key=lambda w: w.seq) if same else None

    def _dispatch(self) -> None:
        if self._busy:
            return
        waiter = self._pick_waiter()
        if waiter is None:
            return

        self._waiters.remove(waiter)
        self._waiting[waiter.provider] = max(0, self._waiting[waiter.provider] - 1)
        self._busy = True
        waiter.granted = True
        if not waiter.future.done():
            waiter.future.set_result(None)

        if self._active_provider == waiter.provider:
            if any(w.provider != waiter.provider for w in self._waiters):
                self._affinity_streak += 1
            else:
                self._affinity_streak = 0
        else:
            self._affinity_streak = 0

    def _abandon(self, waiter: _Waiter) -> None:
        """A waiter was cancelled before it could use its slot."""
        if waiter.granted:
            self._busy = False
        else:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                pass
            self._waiting[waiter.provider] = max(0, self._waiting[waiter.provider] - 1)
        self._dispatch()

    def _release(self) -> None:
        self._busy = False
        self._dispatch()

    async def _acquire(self, provider: Provider, priority: int = int(Priority.NORMAL)) -> None:
        self._ensure_loop()
        waiter = _Waiter(
            provider=provider,
            seq=self._seq,
            future=asyncio.get_running_loop().create_future(),
            priority=int(priority),
        )
        self._seq += 1
        self._waiters.append(waiter)
        self._waiting[provider] += 1
        self._dispatch()
        try:
            await waiter.future
        except BaseException:
            self._abandon(waiter)
            raise

    # -- provider switching -------------------------------------------------
    async def _mem(self) -> int | None:
        try:
            return await asyncio.to_thread(self._mem_probe)
        except Exception:
            return None

    async def _run_evict_ollama(self) -> list[str]:
        evict = self._evict_ollama or evict_all_loaded_ollama_models
        return await evict()

    async def _run_evict_comfyui(self) -> bool:
        evict = self._evict_comfyui or free_comfyui_vram
        return await evict()

    async def _switch_to(self, provider: Provider, info: LeaseInfo) -> None:
        previous = self._active_provider
        info.previous_provider = previous
        info.affinity_streak = self._affinity_streak
        if previous == provider:
            return
        if not self.profile.exclusive:
            self._active_provider = provider  # both can stay resident: record, evict nothing
            return

        started = time.monotonic()
        info.swapped = True
        info.mem_before_mib = await self._mem()
        # Unknown until eviction completes: if this is cancelled midway the next lease
        # sees None and evicts again instead of trusting a half-finished hand-over.
        self._active_provider = None
        if provider == "comfyui":
            info.evicted = await self._run_evict_ollama()
        else:
            info.evicted = ["comfyui"] if await self._run_evict_comfyui() else []
        if info.evicted and settings.gpu_evict_settle_seconds > 0:
            # Both runtimes release VRAM asynchronously (ComfyUI's worker handles /free
            # after the request returns); give the driver a moment before measuring/loading.
            await asyncio.sleep(settings.gpu_evict_settle_seconds)
        info.mem_after_mib = await self._mem()
        info.switch_ms = int((time.monotonic() - started) * 1000)
        self._active_provider = provider

    @asynccontextmanager
    async def lease(
        self,
        provider: Provider,
        *,
        stage: str | None = None,
        skip: bool = False,
        priority: int = int(Priority.NORMAL),
    ) -> AsyncIterator[LeaseInfo]:
        """Hold the GPU for one stage. When several stages are waiting, the dispatcher
        serves the highest `priority` first (FIFO among equals, provider-affinity
        ordering within a level). `skip=True` (a checkpoint hit: nothing will run)
        and `settings.gpu_manage_vram=False` both yield an inert lease: no slot, no
        eviction, empty `meta()`."""
        info = LeaseInfo(
            provider=provider,
            stage=stage,
            profile=self.profile.name,
            priority=Priority(int(priority)).label,
        )
        if skip or not settings.gpu_manage_vram:
            yield info
            return

        info.managed = True
        waiting_since = time.monotonic()
        await self._acquire(provider, int(priority))
        try:
            info.wait_ms = int((time.monotonic() - waiting_since) * 1000)
            await self._switch_to(provider, info)
            yield info
        finally:
            self._release()

    async def flush_if_idle(self) -> None:
        """End-of-run cleanup: if no stage is running or waiting, unload both
        runtimes so the next command starts from a clean card. Best-effort; a
        no-op while the queue is non-empty. Safe to call between products too -
        it does nothing unless the GPU queue is completely idle."""
        if not settings.gpu_manage_vram:
            return
        self._ensure_loop()
        if self._busy or any(self._waiting.values()):
            return
        if self._active_provider is None:
            return

        self._busy = True
        try:
            await self._run_evict_ollama()
            await self._run_evict_comfyui()
        finally:
            self._active_provider = None
            self._busy = False
            self._dispatch()


# Phase-1 name: existing imports and tests use GPUManager.
GPUManager = GPUScheduler

_manager: GPUScheduler | None = None


def get_gpu_manager() -> GPUScheduler:
    """The process-wide manager (created on first use, so settings are read lazily)."""
    global _manager
    if _manager is None:
        _manager = GPUScheduler()
    return _manager


def reset_gpu_manager_for_tests() -> None:
    """Drop the singleton (tests only; production never needs this)."""
    global _manager
    _manager = None
