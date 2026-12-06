"""The zero-video retry in scripts/generate_videos.py.

A video stage where every theme failed still writes an empty `videos`
output, which makes a plain re-run short-circuit as "already complete".
The retry must clear only the video thread and must not pass `fresh=True`
(that would wipe images and selection and re-run the whole pipeline).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from app.core.pipeline import ProductRunResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_videos  # noqa: E402


class _FakeCheckpointer:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def adelete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


def _result(videos: int) -> ProductRunResult:
    return ProductRunResult(url="https://shop/x", videos_generated=videos)


def test_zero_video_product_clears_video_thread_and_retries_once():
    calls: list[bool] = []

    async def run_one(url: str, prefix: str, fresh: bool) -> ProductRunResult:
        calls.append(fresh)
        return _result(2)

    checkpointer = _FakeCheckpointer()
    result = asyncio.run(
        generate_videos._regenerate_empty_video(
            "https://shop/x", _result(0), checkpointer, run_one, "[1/1] "
        )
    )

    # fresh=False is the point: images/selection stay checkpointed.
    assert calls == [False]
    assert checkpointer.deleted == ["videos:shop_x"]
    assert result.videos_generated == 2


def test_product_with_videos_is_not_retried():
    calls: list[bool] = []

    async def run_one(url: str, prefix: str, fresh: bool) -> ProductRunResult:
        calls.append(fresh)
        return _result(3)

    checkpointer = _FakeCheckpointer()
    result = asyncio.run(
        generate_videos._regenerate_empty_video(
            "https://shop/x", _result(2), checkpointer, run_one, "[1/1] "
        )
    )

    assert calls == []
    assert checkpointer.deleted == []
    assert result.videos_generated == 2


def test_failed_product_is_not_retried():
    calls: list[bool] = []

    async def run_one(url: str, prefix: str, fresh: bool) -> ProductRunResult:
        calls.append(fresh)
        return _result(1)

    failed = ProductRunResult(
        url="https://shop/x", status="failed", videos_generated=0
    )
    checkpointer = _FakeCheckpointer()
    result = asyncio.run(
        generate_videos._regenerate_empty_video(
            "https://shop/x", failed, checkpointer, run_one, "[1/1] "
        )
    )

    assert calls == []
    assert checkpointer.deleted == []
    assert result.status == "failed"
