"""
Video generation for a chosen subset of products - the opt-in second pass
that `run_batch.py` deliberately doesn't do.

The important thing about this script is how little it does. It calls the
same `run_product()` the batch runner calls, with `stop_after="videos"`
and nothing else special. There is no "resume from stage 5" logic here,
because there doesn't need to be: for a URL the batch already took through
Agent 5, stages 1-5 are all checkpoint hits and Agent 6 is the only thing
that actually executes (~15 min for 2 approved themes, ~28 min for 3).
For a URL that was never run, or that failed partway, the same call simply
computes whatever is missing first and then does the video - which is
exactly the behavior you'd want from "generate a video for this URL" and
is inherited free from checkpointing rather than implemented here.

So the cost of a row varies by how much of it already exists, and that's
fine and invisible:
    selection-complete URL  -> ~15-28 min  (Agent 6 only)
    never-run URL           -> ~20-42 min  (full pipeline, then video)
    failed-at-scrape URL    -> fails again, fast, and the batch continues

Three ways to say which products:
    python scripts/generate_videos.py https://store.com/products/widget
    python scripts/generate_videos.py --csv picked.csv
    python scripts/generate_videos.py --from-results outputs/batch_results_X.csv --rows 3,7,12-15

`--rows` is 1-based over the *data* rows of the manifest (row 1 = first
product, not the header), and accepts ranges.

## Priority

Video jobs are ~33 minutes each, so the order matters. Products are run high priority
first, then normal, then low, in input order within a level. Priority comes from the
`priority` column of the batch manifest (`run_batch.py` writes it, so `--from-results`
inherits the order the batch used), from a `priority` column in a `--csv` file, or from
`--high <url-or-file>` (repeatable) to raise specific products now. Selection (which
products) is untouched: `--high` only reorders URLs that are already selected, and a
`--high` URL that is not selected is reported and ignored - it is NOT added, because
that would start a ~33-minute job nobody asked for. Priority never skips a product.

Because a mistake here costs hours rather than seconds, the script prints
the selection and a time estimate and asks for confirmation before
starting. `--yes` skips that, for when this is driven from another script
rather than typed.

## Human-in-the-loop gate

Typing specific row numbers (`--rows`) or specific URLs (positional args,
`--csv`) IS the human decision - no further gate is applied to those,
because choosing them one by one already required a person to look at
each one.

`--from-results <manifest>` with **no** `--rows`, though, means "animate
everything that came back ok" - the one path that can silently commit
every GPU-hour in the batch to Agent 5's judgment with no human ever
having looked at a single selected image. That path refuses to run unless
you also pass either:

    --approvals outputs/approvals_<ts>.csv   (written by scripts/review.py)
    --force                                  (explicit, deliberate bypass)

`scripts/review.py` is what produces an approvals file: it walks every
`status=ok` row in a results manifest, shows the image Agent 5 picked for
each theme, and records a decision per theme - approve it, replace it with
another candidate Agent 4 generated for that theme, or skip that theme.
When `--approvals` is given, a product is dropped only if none of its themes
were approved/replaced (and the reason is printed); approved products run
with a theme allowlist and any manual image overrides, so rejecting one
image no longer costs the other themes their videos. This applies on top of
`--rows` too, if you pass both, so an approvals file can also work as a
safety net on a hand-picked list. Old product-level approvals files (one
`url,decision` row per product) still work and mean "all themes".
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from observability import observability as obs  # noqa: E402
from app.agents.image_generation.utils import slugify_url  # noqa: E402
from app.core.gpu_manager import get_gpu_manager  # noqa: E402
from app.core.manifest import (  # noqa: E402
    ManifestWriter,
    default_manifest_path,
    read_high_urls,
    read_manifest_rows,
    read_requests,
    row_priority,
)
from app.core.priority import UrlRequest, describe, mark_high, sort_by_priority  # noqa: E402
from app.core.pipeline import (  # noqa: E402
    LANGGRAPH_CHECKPOINT_DB,
    ProductRunResult,
    open_checkpointer,
    run_product,
)

# Measured on the target hardware (RTX 3050 6GB, 41 frames, 20 steps):
# 923.7s for 2 videos and 1,662.0s for 3 in the latest runs. Used only to
# print an estimate before committing - nothing depends on it being exact.
SECONDS_PER_PRODUCT_ESTIMATE = 1300.0


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def _parse_rows(spec: str) -> list[int]:
    """'3,7,12-15' -> [3, 7, 12, 13, 14, 15], 1-based, de-duplicated, ordered."""
    picked: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start, _, end = chunk.partition("-")
            for n in range(int(start), int(end) + 1):
                if n not in picked:
                    picked.append(n)
        else:
            n = int(chunk)
            if n not in picked:
                picked.append(n)
    return picked


def _select_from_manifest(path: Path, rows_spec: str | None) -> list[UrlRequest]:
    rows = read_manifest_rows(path)
    if not rows:
        raise ValueError(f"{path} has no data rows")

    if rows_spec is None:
        selected = [r for r in rows if (r.get("status") or "").strip() == "ok"]
        if not selected:
            raise ValueError(f"No rows in {path} have status 'ok'")
        return [UrlRequest(r["url"].strip(), row_priority(r)) for r in selected]

    picked = _parse_rows(rows_spec)
    out: list[UrlRequest] = []
    positions: dict[str, int] = {}
    for n in picked:
        if n < 1 or n > len(rows):
            raise ValueError(f"--rows {n} is out of range (manifest has {len(rows)} data rows)")
        url = rows[n - 1]["url"].strip()
        prio = row_priority(rows[n - 1])
        if url in positions:
            # A URL can appear on two manifest rows; keep its first position
            # but let a later row raise its priority, as read_requests does.
            pos = positions[url]
            if prio < out[pos].priority:
                out[pos] = UrlRequest(url, prio)
        else:
            positions[url] = len(out)
            out.append(UrlRequest(url, prio))
    return out


def _load_approvals(path: Path) -> tuple[dict[str, str], dict[str, dict[str, dict]]]:
    """Read an approvals CSV written by review.py.

    Returns (product_level, per_theme):
      product_level: url -> decision, from rows with an empty `theme` column
        (old files, and the fallback when Agent 5's selection is missing).
        Such a decision covers every theme of that product.
      per_theme: url -> {source_setting: {"decision", "image_path"}}, from
        the current per-theme rows. Last entry wins, same as before.

    Files written before per-theme review have no `theme` column at all;
    DictReader returns None for it, which the `or ""` normalizes.
    """
    product_level: dict[str, str] = {}
    per_theme: dict[str, dict[str, dict]] = {}
    for row in read_manifest_rows(path):
        url = (row.get("url") or "").strip()
        if not url:
            continue
        decision = (row.get("decision") or "").strip().lower()
        theme = (row.get("theme") or "").strip()
        if theme:
            per_theme.setdefault(url, {})[theme] = {
                "decision": decision,
                "image_path": (row.get("image_path") or "").strip(),
            }
        else:
            product_level[url] = decision
    return product_level, per_theme


def _apply_approvals(
    requests: list, approvals_path: Path
) -> tuple[list, dict[str, dict]]:
    """Filter URLs by the approvals file and build per-URL review constraints.

    Accepts either UrlRequest entries (priority preserved) or plain URL strings
    (kept for existing callers); each entry is returned in the shape it came in.

    Returns (kept, review_by_url) where review_by_url[url] holds
    `theme_allowlist` (only these source_settings run) and `theme_overrides`
    (setting -> reviewer-chosen image path). A product-level "approved" row
    yields no constraints, so every theme runs exactly as it would without
    review - that keeps old approvals files working unchanged.
    """
    product_level, per_theme = _load_approvals(approvals_path)
    kept: list = []
    review_by_url: dict[str, dict] = {}
    skipped: list[tuple[str, str]] = []

    for item in requests:
        if isinstance(item, UrlRequest):
            req, url = item, item.url
        else:
            req, url = item, str(item)
        themes = per_theme.get(url) or {}
        if themes:
            accepted = {
                setting: entry
                for setting, entry in themes.items()
                if entry["decision"] in ("approved", "replaced")
            }
            if not accepted:
                decisions = ", ".join(sorted({e["decision"] or "not reviewed" for e in themes.values()}))
                skipped.append((url, f"no theme approved ({decisions})"))
                continue
            review_by_url[url] = {
                "theme_allowlist": list(accepted),
                "theme_overrides": {
                    setting: entry["image_path"]
                    for setting, entry in accepted.items()
                    if entry["decision"] == "replaced" and entry["image_path"]
                },
            }
            kept.append(req)
            continue

        decision = product_level.get(url)
        if decision == "approved":
            kept.append(req)  # no constraints - all themes
        else:
            skipped.append((url, decision or "not reviewed"))

    if skipped:
        print(f"\n⚠ {len(skipped)} product(s) skipped by the approvals gate:")
        for url, reason in skipped:
            print(f"  [{reason}] {url}")

    return kept, review_by_url


async def _regenerate_empty_video(
    url: str,
    result: ProductRunResult,
    checkpointer,
    run_one,
    prefix: str,
) -> ProductRunResult:
    """Retry a product whose video stage finished with zero videos.

    Every theme failing still leaves an empty `videos` output in the
    LangGraph checkpoint, which makes a plain re-run short-circuit as
    "already complete". Clearing only the video thread keeps images and
    selection, so the retry costs one video pass, not a full rerun.
    """
    if not (result.ok and not result.videos_generated):
        return result
    print(
        f"{prefix}⚠ 0 videos - clearing the video checkpoint and regenerating\n",
        flush=True,
    )
    await checkpointer.adelete_thread(f"videos:{slugify_url(url)}")
    return await run_one(url, prefix, fresh=False)


def _print_summary(results: list[ProductRunResult], total: int, elapsed: float, out_path: Path) -> None:
    print(f"\n{'=' * 70}\nVIDEO RUN SUMMARY\n{'=' * 70}")

    ok = [r for r in results if r.ok]
    blocked = [r for r in results if r.status == "blocked"]
    failed = [r for r in results if r.status == "failed"]

    print(f"Processed:  {len(results)}/{total}")
    print(f"Succeeded:  {len(ok)}")
    print(f"Blocked:    {len(blocked)}")
    print(f"Failed:     {len(failed)}")
    print(f"Videos:     {sum(r.videos_generated or 0 for r in results)}")
    print(f"Wall clock: {_fmt_duration(elapsed)}")

    if blocked:
        print("\nBlocked by guardrails (not pipeline failures):")
        for r in blocked:
            print(f"  [{r.guardrail_blocked_by}] {r.url}")
            print(f"      {(r.guardrail_reason or '')[:160]}")

    # A product can succeed as a run while producing zero videos - every
    # theme skipped for want of a source image, or retries exhausted (and
    # max_video_gen_retries is 0 by design). That is not a failure of the
    # run, but it IS the thing you'd want to notice.
    empty = [r for r in ok if not r.videos_generated]
    if empty:
        print(f"\n⚠ {len(empty)} product(s) completed with zero videos:")
        for r in empty:
            print(f"  {r.url}")

    if failed:
        print("\nFailures:")
        for r in failed:
            print(f"  [{r.failed_stage}] {r.url}")
            print(f"      {(r.error or '')[:160]}")

    print(f"\nManifest: {out_path}")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate videos (Agent 6) for selected products, resuming from existing checkpoints"
    )
    parser.add_argument("urls", nargs="*", help="One or more product URLs")
    parser.add_argument("--csv", default=None, help="CSV of URLs to animate (same shape as the input urls.csv)")
    parser.add_argument("--from-results", default=None, help="A batch manifest CSV to pick rows out of")
    parser.add_argument(
        "--rows",
        default=None,
        help="With --from-results: 1-based data rows to animate, e.g. '3,7,12-15'. Omit to take every ok row.",
    )
    parser.add_argument(
        "--approvals",
        default=None,
        help="An approvals CSV from scripts/review.py - products with no approved theme are dropped",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the HITL approvals requirement for --from-results with no --rows (use deliberately)",
    )
    parser.add_argument(
        "--high",
        action="append",
        default=[],
        metavar="URL_OR_FILE",
        help="Run this URL (or every URL in this file) first. Repeatable. Only reorders URLs that are "
        "already selected - it never adds one.",
    )
    parser.add_argument("--out", default=None, help="Manifest CSV path (default: outputs/video_results_<timestamp>.csv)")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and recompute every stage")
    parser.add_argument("--verbose", action="store_true", help="Print each stage's full JSON output")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip the confirmation prompt")
    args = parser.parse_args()

    if args.rows and not args.from_results:
        parser.error("--rows only makes sense with --from-results")

    # The HITL gate: "--from-results with no --rows" is the one path that
    # can commit every GPU-hour in a batch to Agent 5's judgment with no
    # human ever having looked at a selected image. Everything else
    # (typing URLs, --csv, or hand-picked --rows) already required a
    # person to choose each one, so it isn't gated further here.
    if args.from_results and not args.rows and not args.approvals and not args.force:
        parser.error(
            "--from-results with no --rows selects every successful product in the "
            "manifest with no review step. Pass one of:\n"
            "  --rows <n,n,n>              review and pick specific rows yourself\n"
            "  --approvals <csv>           from `python scripts/review.py <manifest>`\n"
            "  --force                     explicit bypass - no review at all"
        )

    requests: list[UrlRequest] = []
    index: dict[str, int] = {}

    def add(req: UrlRequest) -> None:
        # first position wins; a duplicate can only raise the priority
        pos = index.get(req.url)
        if pos is None:
            index[req.url] = len(requests)
            requests.append(req)
        elif req.priority < requests[pos].priority:
            requests[pos] = UrlRequest(req.url, req.priority)

    try:
        for url in args.urls:
            add(UrlRequest(url))
        if args.csv:
            for req in read_requests(args.csv, PROJECT_ROOT):
                add(req)
        if args.from_results:
            for req in _select_from_manifest(Path(args.from_results), args.rows):
                add(req)
        high_urls = read_high_urls(args.high, PROJECT_ROOT)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    if not requests:
        parser.error("No URLs given - pass them positionally, or use --csv / --from-results")

    requests, unmatched = mark_high(requests, high_urls)
    if unmatched:
        print(f"⚠ {len(unmatched)} --high URL(s) are not in the selection and were ignored:")
        for u in unmatched:
            print(f"    {u}")

    review_by_url: dict[str, dict] = {}
    if args.approvals:
        requests, review_by_url = _apply_approvals(requests, Path(args.approvals))
        if not requests:
            print("\nNo products remain after the approvals gate. Nothing to do.")
            return

    requests = sort_by_priority(requests)

    estimate = len(requests) * SECONDS_PER_PRODUCT_ESTIMATE
    print(f"{describe(requests)} selected for video generation:")
    for i, req in enumerate(requests, start=1):
        tag = "" if req.priority.label == "normal" else f"  [{req.priority.label}]"
        print(f"  {i:>3}. {req.url}{tag}")
    print(f"\nEstimated: ~{_fmt_duration(estimate)} (~{_fmt_duration(SECONDS_PER_PRODUCT_ESTIMATE)} each)")
    print("Products missing upstream stages will run those first and take longer.")

    if not args.yes:
        answer = input("\nProceed? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("Aborted.")
            return

    out_path = Path(args.out) if args.out else default_manifest_path(PROJECT_ROOT, "video")
    print(f"\n{obs.startup_check()}")
    print(f"Manifest: {out_path}\n")

    results: list[ProductRunResult] = []
    start = time.perf_counter()

    priority_by_url = {req.url: req.priority.label for req in requests}
    try:
        with ManifestWriter(out_path) as manifest:
            async with open_checkpointer(LANGGRAPH_CHECKPOINT_DB) as checkpointer:
                async def run_one(url: str, prefix: str, fresh: bool) -> ProductRunResult:
                    return await run_product(
                        url,
                        stop_after="videos",
                        fresh=fresh,
                        checkpointer=checkpointer,
                        verbose=args.verbose,
                        prefix=prefix,
                        run_label="video",
                        session_id=out_path.stem,
                        priority=priority_by_url.get(url, "normal"),
                        theme_allowlist=review_by_url.get(url, {}).get("theme_allowlist"),
                        theme_overrides=review_by_url.get(url, {}).get("theme_overrides"),
                    )

                for i, req in enumerate(requests, start=1):
                    url = req.url
                    prefix = f"[{i}/{len(requests)}] "
                    tag = "" if req.priority.label == "normal" else f"  [{req.priority.label}]"
                    print(f"{prefix}{url}{tag}", flush=True)

                    result = await run_one(url, prefix, args.fresh)
                    result = await _regenerate_empty_video(
                        url, result, checkpointer, run_one, prefix
                    )

                    results.append(result)
                    await manifest.write(result)

                    if result.ok:
                        print(
                            f"{prefix}✓ {result.videos_generated} video(s) in "
                            f"{_fmt_duration(result.total_elapsed_seconds)}\n",
                            flush=True,
                        )
                    elif result.status == "blocked":
                        print(
                            f"{prefix}⛔ blocked at guardrails "
                            f"({result.guardrail_blocked_by}): "
                            f"{(result.guardrail_reason or '')[:120]}\n",
                            flush=True,
                        )
                    else:
                        print(
                            f"{prefix}✗ failed at {result.failed_stage}: "
                            f"{(result.error or '')[:120]}\n",
                            flush=True,
                        )
    except KeyboardInterrupt:
        # Agent 6 is on LangGraph's own checkpointer, so an interrupt
        # between themes doesn't lose a finished video - re-running this
        # command resumes mid-theme-loop rather than restarting the
        # product. Note that Ctrl-C does not tell ComfyUI to stop the job
        # it's currently running (Video_generation.md Challenge 4); give
        # the GPU a minute before starting anything else.
        print("\n\nInterrupted. Finished videos are checkpointed.", flush=True)
    finally:
        await get_gpu_manager().flush_if_idle()

    _print_summary(results, len(requests), time.perf_counter() - start, out_path)


if __name__ == "__main__":
    asyncio.run(main())