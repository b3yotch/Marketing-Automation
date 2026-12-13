"""Concurrent SQLite checkpoint access must not raise "database is locked".

Phase 2 lets several products run at once, and every product reads and writes
the same LangGraph checkpoint database through the single shared
`AsyncSqliteSaver` that `run_batch.py` opens for the batch. `open_checkpointer`
switches the file to WAL and sets a busy timeout so those overlapping
reads/writes queue instead of colliding. This test drives that path directly:
one saver, many concurrent threads, repeated writes and reads.
"""

from __future__ import annotations

import asyncio
from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.core.pipeline import open_checkpointer


class _State(TypedDict, total=False):
    n: int


def _build_graph():
    graph = StateGraph(_State)
    graph.add_node("step", lambda state: {"n": state.get("n", 0) + 1})
    graph.set_entry_point("step")
    graph.add_edge("step", END)
    return graph


async def test_concurrent_checkpoint_writes_and_reads(tmp_path):
    db_path = tmp_path / "langgraph_checkpoints.db"

    async with open_checkpointer(str(db_path)) as saver:
        # A graph can only be given a checkpointer at compile time, so compile
        # it against the saver that open_checkpointer configured (WAL + timeout).
        compiled = _build_graph().compile(checkpointer=saver)

        async def one_product(i: int) -> None:
            config = {"configurable": {"thread_id": f"thread-{i}"}}
            for attempt in range(3):
                await compiled.ainvoke({"n": attempt}, config)
                snapshot = await compiled.aget_state(config)
                assert snapshot.values.get("n") == attempt + 1

        # 12 products x 3 write+read rounds. If WAL/busy_timeout were missing,
        # an overlapping write would surface as sqlite3.OperationalError:
        # "database is locked" and fail the gather.
        await asyncio.gather(*(one_product(i) for i in range(12)))
