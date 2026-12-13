"""GPU manager: eviction helpers, provider hand-over, lock semantics.
Fake Ollama + ComfyUI endpoints (tests/obs/fake_comfy.py). What these cannot show: that a real
Ollama/ComfyUI actually releases VRAM on keep_alive=0 or /free - the trace records measured
memory before/after each hand-over so the first real run answers that."""
import asyncio
import logging
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(__file__).parent.parent / "obs"))
from fake_comfy import FakeComfy, Scenario  # noqa: E402
from app.core import gpu_manager as gm  # noqa: E402
from app.core.config import settings  # noqa: E402

BOTH = ["qwen3.5:4b", "llama-guard3:1b"]


@pytest.fixture
def fake(monkeypatch):
    f = FakeComfy(Scenario([{"kind": "success"}]))
    f.ollama_loaded = list(BOTH)
    monkeypatch.setattr(settings, "ollama_host", f.url)
    monkeypatch.setattr(settings, "comfyui_server", f.url)
    monkeypatch.setattr(settings, "gpu_evict_settle_seconds", 0.0)
    monkeypatch.setattr(settings, "gpu_manage_vram", True)
    yield f
    f.close()


def run(coro):
    return asyncio.run(coro)


def manager(mem=None, exclusive=True):
    probe = (lambda: next(mem)) if mem is not None else (lambda: None)
    return gm.GPUManager(gm.PROFILES["laptop_6gb" if exclusive else "co_resident"], mem_probe=probe)


# ----------------------------------------------------------------- eviction helpers
def test_evict_all_loaded_ollama_models(fake):
    assert run(gm.evict_all_loaded_ollama_models()) == BOTH
    assert fake.events == ["ps", f"unload:{BOTH[0]}", f"unload:{BOTH[1]}"]
    assert fake.unload_bodies == [{"model": n, "keep_alive": 0} for n in BOTH]     # exact request
    assert fake.ollama_loaded == []


def test_nothing_loaded_means_nothing_unloaded(fake):
    fake.ollama_loaded = []
    assert run(gm.evict_all_loaded_ollama_models()) == [] and fake.events == ["ps"]


def test_one_failing_model_does_not_stop_the_others(fake, caplog):
    fake.fail_unload = {BOTH[0]}
    with caplog.at_level(logging.WARNING, logger="gpu_manager"):
        assert run(gm.evict_all_loaded_ollama_models()) == [BOTH[1]]
    assert any("qwen3.5:4b" in r.message for r in caplog.records)                   # a warning, not an exception


def test_single_model_eviction(fake):
    assert run(gm.evict_ollama_model("qwen3.5:4b")) is True
    fake.fail_unload = {"x"}
    assert run(gm.evict_ollama_model("x")) is False


def test_free_comfyui_sends_the_documented_body(fake):
    assert run(gm.free_comfyui_vram()) is True
    assert fake.free_bodies == [{"unload_models": True, "free_memory": True}]


def test_http_error_from_comfyui_is_a_warning_not_an_exception(fake, caplog):
    fake.free_status = 500
    with caplog.at_level(logging.WARNING, logger="gpu_manager"):
        assert run(gm.free_comfyui_vram()) is False
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_servers_down_never_raise_and_stay_quiet(monkeypatch, caplog):
    monkeypatch.setattr(settings, "ollama_host", "http://127.0.0.1:9")
    monkeypatch.setattr(settings, "comfyui_server", "http://127.0.0.1:9")
    monkeypatch.setattr(settings, "gpu_evict_timeout_seconds", 1.0)
    with caplog.at_level(logging.WARNING, logger="gpu_manager"):
        assert run(gm.evict_all_loaded_ollama_models()) == [] and run(gm.free_comfyui_vram()) is False
    assert not caplog.records            # "nothing is listening" means nothing is loaded: not a warning


# ----------------------------------------------------------------- provider hand-over
def test_handover_sequence_evicts_only_on_a_provider_change(fake):
    g = manager(mem=iter([5900, 400, 5800, 300, 5700, 200]))

    async def go():
        out = []
        for provider in ("ollama", "ollama", "comfyui", "comfyui", "ollama"):
            async with g.lease(provider) as lease:
                out.append(lease)
        return out

    l1, l2, l3, l4, l5 = run(go())
    assert [l.swapped for l in (l1, l2, l3, l4, l5)] == [True, False, True, False, True]
    assert [l.previous_provider for l in (l1, l2, l3, l4, l5)] == [None, "ollama", "ollama", "comfyui", "comfyui"]
    # first lease: previous provider unknown -> free ComfyUI; ollama->comfyui: unload Ollama; comfyui->ollama: free ComfyUI
    assert fake.events == ["free", "ps", f"unload:{BOTH[0]}", f"unload:{BOTH[1]}", "free"]
    assert l3.evicted == BOTH and l1.evicted == ["comfyui"] and l2.evicted == [] and l4.evicted == []
    assert (l3.mem_before_mib, l3.mem_after_mib) == (5800, 300)                      # measured around the swap
    assert g.active_provider == "ollama"


def test_lease_meta_has_the_trace_keys(fake):
    g = manager(mem=iter([5900, 400]))

    async def go():
        async with g.lease("comfyui", stage="images") as lease:
            return lease.meta()

    meta = run(go())
    assert meta["gpu_provider"] == "comfyui" and meta["vram_provider_swapped"] is True
    assert meta["gpu_previous_provider"] == "none" and meta["gpu_evicted"] == BOTH
    assert isinstance(meta["gpu_queue_wait_ms"], int) and isinstance(meta["gpu_switch_ms"], int)
    assert (meta["gpu_mem_before_switch_mib"], meta["gpu_mem_after_switch_mib"]) == (5900, 400)
    assert meta["gpu_profile"] == "laptop_6gb"


def test_co_resident_profile_serialises_but_never_evicts(fake):
    g = manager(exclusive=False)

    async def go():
        metas = []
        for provider in ("ollama", "comfyui", "ollama"):
            async with g.lease(provider) as lease:
                metas.append(lease.meta())
        return metas

    metas = run(go())
    assert fake.events == [] and all(m["vram_provider_swapped"] is False for m in metas)
    assert [m["gpu_previous_provider"] for m in metas] == ["none", "ollama", "comfyui"]


def test_skip_and_disabled_leases_are_inert(fake, monkeypatch):
    g = manager()

    async def go():
        async with g.lease("comfyui", skip=True) as a:
            skipped = a.meta()
        monkeypatch.setattr(settings, "gpu_manage_vram", False)
        async with g.lease("comfyui") as b:
            disabled = b.meta()
        return skipped, disabled

    assert run(go()) == ({}, {}) and fake.events == [] and g.active_provider is None


def test_unknown_profile_falls_back_to_evicting(caplog):
    with caplog.at_level(logging.WARNING, logger="gpu_manager"):
        assert gm.get_profile("nope").name == "laptop_6gb"
    assert caplog.records


# ----------------------------------------------------------------- lock semantics
def test_strict_concurrency_one_and_queue_wait_is_measured(fake):
    g = manager()
    active = {"now": 0, "max": 0}

    async def job(provider, hold):
        async with g.lease(provider) as lease:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            await asyncio.sleep(hold)
            active["now"] -= 1
            return lease.wait_ms

    async def go():
        return await asyncio.gather(*[job(p, 0.15) for p in ("ollama", "comfyui", "ollama", "comfyui", "ollama")])

    waits = run(go())
    assert active["max"] == 1                      # never two leases at once
    assert waits[0] < 100 and max(waits) >= 400    # the last task queued behind four holders


def test_lease_released_when_the_body_raises(fake):
    g = manager()

    async def go():
        with pytest.raises(RuntimeError):
            async with g.lease("ollama"):
                raise RuntimeError("stage blew up")
        async with asyncio.timeout(2):
            async with g.lease("ollama") as lease:
                return lease.swapped

    assert run(go()) is False                      # re-acquired immediately; same provider, no swap


def test_cancelling_the_holder_releases_the_lock_for_the_waiter(fake):
    g = manager()

    async def go():
        entered = asyncio.Event()

        async def holder():
            async with g.lease("ollama"):
                entered.set()
                await asyncio.sleep(60)

        h = asyncio.ensure_future(holder())
        await entered.wait()
        waiter = asyncio.ensure_future(_acquire(g))
        await asyncio.sleep(0.05)
        h.cancel()
        with pytest.raises(asyncio.CancelledError):
            await h
        return await asyncio.wait_for(waiter, 2)

    async def _acquire(g):
        async with g.lease("comfyui") as lease:
            return lease.swapped

    assert run(go()) is True


def test_cancelled_midway_through_a_swap_forces_another_eviction(fake, monkeypatch):
    g = manager()
    calls = []

    async def slow_evict():
        calls.append("evict")
        await asyncio.sleep(60)
        return []

    async def go():
        monkeypatch.setattr(gm, "evict_all_loaded_ollama_models", slow_evict)
        t = asyncio.ensure_future(_enter(g))
        await asyncio.sleep(0.1)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert g.active_provider is None           # a half-finished hand-over is not trusted
        monkeypatch.undo()
        monkeypatch.setattr(settings, "ollama_host", fake.url)
        monkeypatch.setattr(settings, "comfyui_server", fake.url)
        monkeypatch.setattr(settings, "gpu_evict_settle_seconds", 0.0)
        async with g.lease("comfyui") as lease:
            return lease.swapped, lease.evicted

    async def _enter(g):
        async with g.lease("comfyui"):
            pass

    swapped, evicted = run(go())
    assert calls == ["evict"] and swapped is True and evicted == BOTH


def test_one_manager_survives_several_event_loops(fake):
    g = manager()

    async def once():
        async with g.lease("ollama") as lease:
            return lease.swapped

    assert run(once()) is True and run(once()) is True      # new loop: state unknown, so it re-evicts; no loop-binding error
