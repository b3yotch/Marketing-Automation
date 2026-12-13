"""
Verification for the Phase-2 GPU scheduler (app/core/gpu_manager.py).

This does not touch a real GPU, Ollama or ComfyUI. It drives the real
`GPUScheduler` with injected eviction callables and mocked stage latencies, then
asserts the scheduling properties the pipeline relies on:

  * strict downstream order per product: scrape -> extract -> guard -> creative
    -> prompts -> image -> selection;
  * scrape (1a) and the cloud stages (2, 3) run concurrently across products;
  * at most one GPU stage body is active at any instant (concurrency == 1);
  * provider affinity: all three products finish their Ollama work before the
    single switch to ComfyUI, and a continuous Ollama stream cannot starve a
    waiting ComfyUI job past `max_affinity_streak`.

Run standalone:
    python scripts/test_gpu_scheduler.py

It is also collectable by pytest (`pytest scripts/test_gpu_scheduler.py`).
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings  # noqa: E402
from app.core.gpu_manager import GPUScheduler, PROFILES  # noqa: E402


@dataclass
class Event:
    t: float
    kind: str  # start | end | gpu_enter | gpu_exit | swap | evict
    product: str = ""
    stage: str = ""
    provider: str = ""


@dataclass
class Harness:
    scheduler: GPUScheduler
    events: list[Event] = field(default_factory=list)
    active_gpu: int = 0
    max_active_gpu: int = 0
    evictions: list[tuple[str, float]] = field(default_factory=list)
    per_product_stages: dict[str, list[str]] = field(default_factory=dict)

    def record(self, kind: str, product: str = "", stage: str = "", provider: str = "") -> None:
        self.events.append(Event(time.monotonic(), kind, product, stage, provider))

    async def gpu_stage(self, product: str, stage: str, provider: str, latency: float) -> None:
        async with self.scheduler.lease(provider, stage=stage) as lease:
            self.record("gpu_enter", product, stage, provider)
            if lease.swapped:
                self.record("swap", product, stage, provider)
            self.active_gpu += 1
            self.max_active_gpu = max(self.max_active_gpu, self.active_gpu)
            try:
                await asyncio.sleep(latency)
            finally:
                self.active_gpu -= 1
                self.record("gpu_exit", product, stage, provider)

    async def unlocked_stage(self, product: str, stage: str, latency: float) -> None:
        self.record("start", product, stage)
        await asyncio.sleep(latency)
        self.record("end", product, stage)

    def intervals(self, stage: str) -> list[tuple[float, float, str]]:
        starts: dict[str, float] = {}
        out: list[tuple[float, float, str]] = []
        for event in self.events:
            if event.stage != stage:
                continue
            if event.kind in ("start", "gpu_enter"):
                starts[event.product] = event.t
            elif event.kind in ("end", "gpu_exit") and event.product in starts:
                out.append((starts.pop(event.product), event.t, event.product))
        return out


def _overlap(a: tuple[float, float, str], b: tuple[float, float, str]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _install_fast_settings():
    """Disable the eviction settle sleep and force the VRAM layer on for the test."""
    saved = (settings.gpu_manage_vram, settings.gpu_evict_settle_seconds)
    settings.gpu_manage_vram = True
    settings.gpu_evict_settle_seconds = 0.0
    return saved


def _restore_settings(saved) -> None:
    settings.gpu_manage_vram, settings.gpu_evict_settle_seconds = saved


def _make_harness(max_affinity_streak: int = 5) -> Harness:
    evictions: list[tuple[str, float]] = []

    async def evict_ollama() -> list[str]:
        evictions.append(("ollama", time.monotonic()))
        return ["qwen3.5:4b", "llama-guard3:1b"]

    async def evict_comfyui() -> bool:
        evictions.append(("comfyui", time.monotonic()))
        return True

    scheduler = GPUScheduler(
        profile=PROFILES["laptop_6gb"],
        mem_probe=lambda: 1024,
        max_affinity_streak=max_affinity_streak,
        evict_ollama=evict_ollama,
        evict_comfyui=evict_comfyui,
    )
    harness = Harness(scheduler=scheduler)
    harness.evictions = evictions
    return harness


async def _run_three_products() -> Harness:
    harness = _make_harness(max_affinity_streak=5)
    barrier = asyncio.Barrier(3)

    async def product(name: str) -> None:
        stages: list[str] = []
        harness.per_product_stages[name] = stages

        # 1a: scrape. All three wait on the barrier so their Playwright work
        # genuinely overlaps (it is deliberately outside the GPU slot).
        await barrier.wait()
        stages.append("scrape")
        await harness.unlocked_stage(name, "scrape", 0.06)

        # 1b: extraction retry window (one lease for the whole window).
        stages.append("extract")
        await harness.gpu_stage(name, "extract", "ollama", 0.03)

        # Guardrails, still Ollama - must not force a provider switch.
        stages.append("guard")
        await harness.gpu_stage(name, "guard", "ollama", 0.01)

        # 2 and 3: cloud/network work, no GPU slot.
        stages.append("creative")
        await harness.unlocked_stage(name, "creative", 0.04)
        stages.append("prompts")
        await harness.unlocked_stage(name, "prompts", 0.02)

        # 4 and 5: local GPU stages, different providers.
        stages.append("image")
        await harness.gpu_stage(name, "image", "comfyui", 0.05)
        stages.append("selection")
        await harness.gpu_stage(name, "selection", "ollama", 0.02)

    await asyncio.gather(*(product(f"url{i}") for i in range(1, 4)))
    return harness


async def test_provider_affinity_batching_and_ordering() -> None:
    saved = _install_fast_settings()
    try:
        harness = await _run_three_products()
    finally:
        _restore_settings(saved)

    expected = ["scrape", "extract", "guard", "creative", "prompts", "image", "selection"]
    for name, stages in harness.per_product_stages.items():
        assert stages == expected, f"{name} ran {stages}, expected {expected}"

    # strict GPU concurrency: never two stage bodies at once
    assert harness.max_active_gpu == 1, f"max concurrent GPU stages = {harness.max_active_gpu}"

    # scrape concurrency: all three intervals overlap each other
    scrapes = harness.intervals("scrape")
    assert len(scrapes) == 3
    for i in range(3):
        for j in range(i + 1, 3):
            assert _overlap(scrapes[i], scrapes[j]), f"scrapes did not overlap: {scrapes[i]} {scrapes[j]}"

    # cloud concurrency: creative intervals overlap across products, and at
    # least one cloud interval overlaps another product's GPU stage.
    creatives = harness.intervals("creative")
    assert any(_overlap(creatives[i], creatives[j]) for i in range(3) for j in range(i + 1, 3))

    gpu_intervals = harness.intervals("extract") + harness.intervals("guard") + harness.intervals("image")
    cloud_intervals = creatives + harness.intervals("prompts")
    assert any(
        _overlap(cloud, gpu) and cloud[2] != gpu[2]
        for cloud in cloud_intervals
        for gpu in gpu_intervals
    ), "no cloud stage overlapped another product's GPU stage"

    # provider-affinity batching: every Ollama extract/guard ended before the
    # first ComfyUI image began, and the run switched to ComfyUI exactly once.
    ollama_exits = [
        t
        for t, _, h in _kind_events(harness, "gpu_exit")
        if h.provider == "ollama" and h.stage in ("extract", "guard")
    ]
    comfy_enters = [
        t
        for t, _, h in _kind_events(harness, "gpu_enter")
        if h.provider == "comfyui" and h.stage == "image"
    ]
    assert comfy_enters, "ComfyUI stage never ran"
    assert max(ollama_exits) <= min(comfy_enters), (
        "an Ollama stage ran after the switch to ComfyUI: "
        f"last ollama={max(ollama_exits)} first comfy={min(comfy_enters)}"
    )

    comfy_swaps = [h for _, kind, h in _kind_events(harness, "swap") if h.provider == "comfyui"]
    assert len(comfy_swaps) == 1, f"expected one switch to ComfyUI, got {len(comfy_swaps)}"
    assert sum(1 for name, _ in harness.evictions if name == "ollama") == 1, (
        f"expected one Ollama eviction (the single switch to ComfyUI), got {harness.evictions}"
    )
    print("PASS test_provider_affinity_batching_and_ordering")


def _kind_events(harness: Harness, kind: str) -> list[tuple[float, str, Event]]:
    return [(e.t, e.kind, e) for e in harness.events if e.kind == kind]


async def test_starvation_guard_allows_comfy_through() -> None:
    saved = _install_fast_settings()
    try:
        harness = _make_harness(max_affinity_streak=2)
        order: list[str] = []
        holding = asyncio.Event()
        release = asyncio.Event()

        # Hold the card with Ollama until the ComfyUI waiter and a stream of
        # Ollama waiters have all queued up, so the affinity guard is actually
        # exercised instead of the scheduler being idle when ComfyUI arrives.
        async def holder() -> None:
            async with harness.scheduler.lease("ollama", stage="warm"):
                order.append("warm")
                holding.set()
                await release.wait()

        holder_task = asyncio.create_task(holder())
        await holding.wait()

        async def comfy_job() -> None:
            async with harness.scheduler.lease("comfyui", stage="comfy"):
                order.append("comfy")

        async def ollama_job(i: int) -> None:
            async with harness.scheduler.lease("ollama", stage=f"ollama-{i}"):
                order.append(f"ollama-{i}")
                await asyncio.sleep(0.005)

        # ComfyUI queues first, then continuous Ollama work. Affinity may serve
        # Ollama first to keep the model warm, but the streak cap must hand the
        # card over after at most `max_affinity_streak` Ollama leases.
        comfy_task = asyncio.create_task(comfy_job())
        ollama_tasks = [asyncio.create_task(ollama_job(i)) for i in range(10)]
        await asyncio.sleep(0.02)  # let every waiter register
        release.set()
        await asyncio.gather(holder_task, comfy_task, *ollama_tasks)
    finally:
        _restore_settings(saved)

    assert "comfy" in order, f"ComfyUI was starved: {order}"
    served_before_comfy = order[: order.index("comfy")]
    ollama_before = [s for s in served_before_comfy if s.startswith("ollama-")]
    assert len(ollama_before) <= 2, (
        f"ComfyUI waited for {len(ollama_before)} Ollama leases (cap is 2): {order}"
    )
    print("PASS test_starvation_guard_allows_comfy_through")


if __name__ == "__main__":
    asyncio.run(test_provider_affinity_batching_and_ordering())
    asyncio.run(test_starvation_guard_allows_comfy_through())
    print("all GPU scheduler checks passed")
