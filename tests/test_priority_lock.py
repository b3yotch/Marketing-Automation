"""The GPU lock is priority-ordered: highest priority first, FIFO among equals, never lost to a
cancel, never shared. Pure asyncio - no servers."""
import asyncio
import random
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, ROOT)
from app.core import gpu_manager as gm  # noqa: E402
from app.core.priority import Priority  # noqa: E402

H, N, L = int(Priority.HIGH), int(Priority.NORMAL), int(Priority.LOW)


def run(coro):
    return asyncio.run(coro)


def test_highest_priority_first_fifo_among_equals():
    async def go():
        lock, order = gm._PriorityLock(), []
        await lock.acquire(N)                                   # holder

        async def waiter(name, prio):
            await lock.acquire(prio)
            order.append(name)
            lock.release()

        tasks = []
        for name, prio in [("low1", L), ("normal1", N), ("high1", H), ("normal2", N), ("high2", H), ("low2", L)]:
            tasks.append(asyncio.ensure_future(waiter(name, prio)))
            await asyncio.sleep(0)                              # fix the arrival order
        lock.release()
        await asyncio.gather(*tasks)
        return order

    assert run(go()) == ["high1", "high2", "normal1", "normal2", "low1", "low2"]


def test_a_cancelled_waiter_is_skipped_and_the_lock_is_not_lost():
    async def go():
        lock = gm._PriorityLock()
        await lock.acquire(N)
        got = []

        async def waiter(name, prio):
            await lock.acquire(prio)
            got.append(name)
            lock.release()

        high = asyncio.ensure_future(waiter("high", H))
        normal = asyncio.ensure_future(waiter("normal", N))
        await asyncio.sleep(0.01)
        high.cancel()
        with pytest.raises(asyncio.CancelledError):
            await high
        lock.release()
        await asyncio.wait_for(normal, 2)
        return got, lock._locked

    assert run(go()) == (["normal"], False)


def test_cancel_after_the_lock_was_handed_over_passes_it_on():
    async def go():
        lock = gm._PriorityLock()
        await lock.acquire(N)
        got = []

        async def waiter(name, prio):
            await lock.acquire(prio)
            got.append(name)
            lock.release()

        first = asyncio.ensure_future(waiter("first", H))
        second = asyncio.ensure_future(waiter("second", N))
        await asyncio.sleep(0.01)
        lock.release()          # ownership goes straight to `first`...
        first.cancel()          # ...which is cancelled before it ever runs
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, 2)
        return got, lock._locked

    assert run(go()) == (["second"], False)


def test_no_barging_when_the_lock_changes_hands():
    async def go():
        lock = gm._PriorityLock()
        await lock.acquire(N)
        queued = asyncio.ensure_future(lock.acquire(L))
        await asyncio.sleep(0.01)
        lock.release()                                   # handed to `queued`; the lock never becomes free
        assert lock._locked is True
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(lock.acquire(H), 0.05)   # a high-priority newcomer must still wait its turn
        await queued
        lock.release()
        return lock._locked

    assert run(go()) is False


def test_mutual_exclusion_under_random_contention():
    async def go():
        lock, active, worst = gm._PriorityLock(), [0], [0]

        async def job(prio):
            await lock.acquire(prio)
            active[0] += 1
            worst[0] = max(worst[0], active[0])
            await asyncio.sleep(random.random() * 0.003)
            active[0] -= 1
            lock.release()

        await asyncio.gather(*[job(random.choice((H, N, L))) for _ in range(60)])
        return worst[0]

    assert run(go()) == 1


def test_lease_serves_the_highest_priority_waiter_and_records_it():
    manager = gm.GPUManager(gm.PROFILES["co_resident"], mem_probe=lambda: None)   # no eviction traffic

    async def go():
        order, metas = [], {}
        entered = asyncio.Event()

        async def holder():
            async with manager.lease("ollama", priority=N):
                entered.set()
                await asyncio.sleep(0.1)

        async def waiter(name, prio):
            async with manager.lease("ollama", stage=name, priority=prio) as lease:
                order.append(name)
                metas[name] = lease.meta()

        h = asyncio.ensure_future(holder())
        await entered.wait()
        ws = []
        for name, prio in [("low", L), ("normal", N), ("high", H)]:
            ws.append(asyncio.ensure_future(waiter(name, prio)))
            await asyncio.sleep(0)
        await asyncio.gather(h, *ws)
        return order, metas

    order, metas = run(go())
    assert order == ["high", "normal", "low"]
    assert [metas[n]["gpu_priority"] for n in ("high", "normal", "low")] == ["high", "normal", "low"]