"""
The results manifest - one CSV row per product, written by both entry
points.

Deliberately one schema for both `run_batch.py` (which stops at Agent 5)
and `generate_videos.py` (which goes all the way through Agent 6), rather
than two shapes. `videos_generated` is simply blank on a run that never
attempted video, which keeps the two files diffable/concatenable in pandas
without reconciling columns. The cost is one mostly-empty column in the
batch manifest; the benefit is that "what happened to this URL" has one
answer shape no matter which command produced it.

Rows are written and flushed **as each product finishes**, not buffered
until the end. A 50-row batch is ~8 hours of wall clock and will
occasionally be interrupted (Ctrl-C, a reboot, a power cut); buffering
would mean an interrupt at row 47 loses the record of rows 1-46 even
though all their work is safely checkpointed on disk. Flushing per row
also means you can `tail -f` or open the CSV mid-run to see progress
without attaching to the terminal, which is most of what question 3 (see
the design discussion) actually wanted.
"""

from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
from pathlib import Path

from app.core.pipeline import ProductRunResult
from app.core.priority import Priority, UrlRequest, parse_priority

COLUMNS = [
    "url",
    "status",           # ok | failed | blocked (failed a guardrail)
    "stage_reached",    # last stage that completed
    "error",            # populated only on failure/block
    "guardrail",        # invalid_page | unsafe | guard_error; blank when not blocked
    "guardrail_reason", # human-readable verdict from Llama Guard / page validity
    "themes_completed", # "2/3"
    "total_images",
    "selection_flags",  # themes that came back selected_below_threshold
    "videos_generated", # blank when video was never attempted
    "elapsed_seconds",
    "finished_at",      # UTC, so a long batch's row ordering is auditable
    "trace_id",         # Langfuse trace id - blank when tracing isn't configured;
                         # scripts/review.py uses this to attach the HITL decision
                         # to the right trace without needing the original object
    "priority",         # high | normal | low - the order this product was queued in
]


class ManifestWriter:
    """
    Append-mode CSV writer that flushes after every row.

    Used as a context manager so the file handle closes cleanly on
    KeyboardInterrupt as well as on normal completion.
    """

    def __init__(self, path: Path):
        self.path = path
        self._fh = None
        self._writer = None
        # Concurrent product tasks share one writer. Created lazily inside the
        # running loop so the object is still constructible outside asyncio.
        self._lock: asyncio.Lock | None = None

    def __enter__(self) -> "ManifestWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=COLUMNS)
        self._writer.writeheader()
        self._fh.flush()
        return self

    def __exit__(self, *exc_info) -> None:
        if self._fh is not None:
            self._fh.close()

    async def write(self, result: ProductRunResult) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            self._writer.writerow(
                {
                    "url": result.url,
                    "status": result.status,
                    "stage_reached": result.failed_stage or result.stage_reached,
                    "error": (result.error or "").replace("\n", " ")[:500],
                    "guardrail": result.guardrail_blocked_by or "",
                    "guardrail_reason": (result.guardrail_reason or "").replace("\n", " ")[:300],
                    "themes_completed": result.themes_fraction,
                    "total_images": result.total_images,
                    # "; " not "," so the field stays readable even though the
                    # csv module would quote a comma-separated one correctly.
                    "selection_flags": "; ".join(result.selection_flags),
                    "videos_generated": (
                        "" if result.videos_generated is None else result.videos_generated
                    ),
                    "elapsed_seconds": f"{result.total_elapsed_seconds:.1f}",
                    "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "trace_id": result.trace_id or "",
                    "priority": getattr(result, "priority", "normal"),
                }
            )
            self._fh.flush()


def read_manifest_rows(path: Path) -> list[dict]:
    """Shared by generate_videos.py and scripts/review.py - both need the
    same 'open a results manifest as plain dicts' operation."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def row_priority(row: dict) -> Priority:
    """Priority recorded on a manifest row. Manifests written before the column existed
    (or hand-edited ones) read as normal rather than failing."""
    return parse_priority(row.get("priority"), strict=False)


def default_manifest_path(project_root: Path, kind: str) -> Path:
    """
    outputs/<kind>_results_<utc timestamp>.csv - timestamped rather than a
    fixed filename so a second batch run doesn't silently overwrite the
    manifest of the first. Pass --out to pin it if you'd rather it did.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return project_root / "outputs" / f"{kind}_results_{stamp}.csv"


def read_urls(source: str, project_root: Path) -> list[str]:
    """The URLs of `read_requests`, in the same order (kept for existing callers)."""
    return [r.url for r in read_requests(source, project_root)]


def read_high_urls(values: list[str], project_root: Path) -> list[str]:
    """The URLs named by repeated `--high` options. Each value is a URL or a path to a
    CSV/list of URLs (same formats as the main input)."""
    out: list[str] = []
    for value in values:
        out.extend(read_urls(value, project_root))
    return out


def read_requests(source: str, project_root: Path) -> list[UrlRequest]:
    """
    Accepts either a bare URL or a path to a CSV of them.

    An optional `priority` column (high / normal / low, blank = normal) sets each URL's
    priority; an unrecognised value raises ValueError naming the row, so a typo fails at
    start-up instead of silently running as normal. A URL that appears twice keeps its
    first position and takes the HIGHER of its priorities.

    The CSV may have a header row with a `url` column (extra columns are
    ignored, so you can keep notes/SKUs alongside), or be a plain
    single-column list with no header at all - both shapes turn up in
    practice and sniffing for a literal "url" header is enough to tell
    them apart. Blank lines and `#` comments are skipped, and duplicates
    are dropped while preserving first-seen order (re-running a duplicate
    would be a checkpoint hit and therefore harmless, just noise in the
    manifest).
    """
    if source.startswith("http://") or source.startswith("https://"):
        return [UrlRequest(source)]

    path = Path(source)
    if not path.is_absolute():
        path = (project_root / source) if not path.exists() else path
    if not path.exists():
        raise FileNotFoundError(f"No such URL source: {source}")

    requests: list[UrlRequest] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        # Keep the csv record number alongside each non-blank row: error messages
        # name the row a user sees in the file, so blank lines must still count.
        numbered = [
            (n, r)
            for n, r in enumerate(reader, start=1)
            if r and any(cell.strip() for cell in r)
        ]

    if not numbered:
        return []

    header = [c.strip().lower() for c in numbered[0][1]]
    pidx = header.index("priority") if "priority" in header else None
    if "url" in header:
        idx = header.index("url")
        body = numbered[1:]
    else:
        idx = 0
        body = numbered
        pidx = None  # a headerless list has no priority column

    positions: dict[str, int] = {}
    for n, row in body:
        if idx >= len(row):
            continue
        value = row[idx].strip()
        if not value or value.startswith("#"):
            continue
        raw = row[pidx] if pidx is not None and pidx < len(row) else ""
        prio = parse_priority(raw, where=f"{path.name}, row {n}: {value}")
        if value in positions:
            pos = positions[value]
            if prio < requests[pos].priority:
                requests[pos] = UrlRequest(value, prio)
        else:
            positions[value] = len(requests)
            requests.append(UrlRequest(value, prio))

    return requests