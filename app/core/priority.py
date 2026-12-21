"""
Product priority: which URLs get processed (and get the GPU) first.

Three levels - high, normal, low - set per URL in the input CSV (an optional `priority`
column) and/or by `--high <url-or-file>` on the command line. Priority only ever changes
ORDER; it never skips, caps or drops a product. Within a level, input order is kept (the
sort is stable), and there is deliberately no ageing: a batch is finite, so "low last"
cannot starve anything forever.

Where it takes effect:
  * run_batch.py / generate_videos.py sort their work list by priority before processing,
    so a high-priority product is the first one started (and, for generate_videos, the
    first ~33-minute video job).
  * The GPU lock hands over to the highest-priority waiting stage, FIFO within a level
    (gpu_manager.py). With products run one at a time nothing ever waits, so this only
    starts to matter once products overlap.
  * The level is recorded on the manifest row and the Langfuse trace (tag + metadata) so
    you can check whether high-priority products really waited less.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable


class Priority(IntEnum):
    HIGH = 0       # lower value sorts (and is served) first
    NORMAL = 1
    LOW = 2

    @property
    def label(self) -> str:
        return self.name.lower()


_BY_NAME = {p.label: p for p in Priority}


def parse_priority(value: object, *, where: str = "", strict: bool = True) -> Priority:
    """'high' / 'normal' / 'low' (any case, surrounding space ignored); blank or None is
    normal. An unrecognised value raises ValueError naming `where` - at the start of a run,
    before hours of work - unless strict=False (machine-written manifests), which degrades
    to normal."""
    if isinstance(value, Priority):
        return value
    text = ("" if value is None else str(value)).strip().lower()
    if not text:
        return Priority.NORMAL
    found = _BY_NAME.get(text)
    if found is not None:
        return found
    if not strict:
        return Priority.NORMAL
    where_text = f" ({where})" if where else ""
    raise ValueError(f"Unknown priority {value!r}{where_text}; expected one of: {', '.join(_BY_NAME)}")


@dataclass(frozen=True)
class UrlRequest:
    url: str
    priority: Priority = Priority.NORMAL


def _norm(url: str) -> str:
    return url.strip().rstrip("/")


def sort_by_priority(requests: Iterable[UrlRequest]) -> list[UrlRequest]:
    """High first, then normal, then low; input order preserved within a level."""
    return sorted(requests, key=lambda r: r.priority)


def mark_high(requests: Iterable[UrlRequest], high_urls: Iterable[str]) -> tuple[list[UrlRequest], list[str]]:
    """Raises the listed URLs to high. Only URLs that are already in the work list are
    affected: an unmatched --high URL is returned for the caller to warn about rather than
    silently added (a typo would otherwise queue a stranger's page, and for videos a
    ~33-minute job). Matching ignores surrounding space and a trailing slash."""
    wanted = {_norm(u): u for u in high_urls if u and u.strip()}
    seen: set[str] = set()
    out: list[UrlRequest] = []
    for r in requests:
        key = _norm(r.url)
        if key in wanted:
            seen.add(key)
            out.append(UrlRequest(r.url, Priority.HIGH))
        else:
            out.append(r)
    return out, [wanted[k] for k in wanted if k not in seen]


def describe(requests: Iterable[UrlRequest]) -> str:
    reqs = list(requests)
    counts = {p: sum(1 for r in reqs if r.priority == p) for p in Priority}
    parts = [f"{counts[p]} {p.label}" for p in Priority if counts[p]]
    return f"{len(reqs)} product(s)" + (f" ({', '.join(parts)})" if len(parts) > 1 else "")