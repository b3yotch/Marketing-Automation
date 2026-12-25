"""
Bulk (and single-URL) runner: Research -> Creative Strategy -> Prompt
Generation -> Image Generation -> Image Selection. Stops there, always.

Video generation is NOT part of this command by design, not by omission.
On the target hardware Agent 6 is ~15-28 minutes per product against ~5-9
minutes for everything upstream of it combined - ~75% of a full run's wall
clock for the one output you'd most want a human to approve before paying
for. So this command produces the reviewable artifact (selected images per
theme, plus a manifest saying which selections were made below Agent 5's
confidence threshold) and `generate_videos.py` spends the GPU hours on
whichever subset survives that review.

Single URL and CSV are the same code path - a single URL is just a
one-row batch. There is no separate "full pipeline" mode any more.

Usage:
    python scripts/run_batch.py urls.csv
    python scripts/run_batch.py https://store.com/products/widget
    python scripts/run_batch.py urls.csv --out outputs/october_batch.csv
    python scripts/run_batch.py urls.csv --fresh
    python scripts/run_batch.py urls.csv --stop-after prompts
    python scripts/run_batch.py urls.csv --concurrency 1
    python scripts/run_batch.py urls.csv --verbose
    python scripts/run_batch.py urls.csv --high urgent.csv --high https://store.com/products/widget

Priority: an optional `priority` column in the CSV (high / normal / low; blank = normal)
and/or `--high <url-or-file>` (repeatable) puts those products first. Products are
processed high, then normal, then low, in input order within each level. It only changes
ORDER - nothing is skipped. A `--high` URL that is not in the batch is reported and
ignored, not added.

--stop-after {research,creative,prompts,images,selection} stops earlier
still; `selection` is the default and `videos` is deliberately not an
accepted value here (use generate_videos.py, which exists precisely so
that spending ~15-28 min/product is always an explicit act).

Concurrency: bounded, not free-for-all. `--concurrency N` keeps up to N
products in flight (Playwright scrape, Tavily/Groq cloud work), but every
GPU stage still takes the same single slot from app/core/gpu_manager.py:
only one of them can use the RTX 3050 at a time, and the provider-affinity
scheduler keeps Ollama or ComfyUI loaded for a whole batch of stages before
switching. The concurrency is therefore for the ~12-16% of a run that is
I/O, not for the GPU. `--concurrency 1` restores the old strictly
sequential behavior. ComfyUI's single-threaded server still never sees two
clients because the GPU lease wraps the entire image/video stage.

Failure isolation: per-row. `run_product` never raises for a stage failure
and never exits, so a bad URL costs that row and nothing else. No
batch-level retry mechanism exists on top, and that's the point of already
having per-product checkpointing - re-running this exact command reruns
only what didn't finish, at checkpoint-hit cost for everything that did.
Fixing three bad rows means fixing the CSV and re-running the whole file.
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
from app.agents.image_generation.utils import distribute_total  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.gpu_manager import get_gpu_manager  # noqa: E402
from app.core.manifest import (  # noqa: E402
    ManifestWriter,
    default_manifest_path,
    read_high_urls,
    read_requests,
)
from app.core.priority import describe, mark_high, sort_by_priority  # noqa: E402
from app.core.pipeline import (  # noqa: E402
    LANGGRAPH_CHECKPOINT_DB,
    STAGE_ORDER,
    ProductRunResult,
    open_checkpointer,
    run_product,
)


def _prompt_positive_int(prompt: str, default: int | None) -> int | None:
    """Ask the user for a positive integer, allowing Enter for default."""
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a whole number >= 1 (or press Enter for default).")
            continue
        if value < 1:
            print("Please enter a whole number >= 1.")
            continue
        return value


def _resolve_themes_and_images(
    cli_themes: int | None,
    cli_images: int | None,
    stop_after: str,
    *,
    interactive: bool,
) -> tuple[int | None, int]:
    """Resolve theme/image counts from CLI flags, interactive prompt, or defaults."""
    ask_themes = STAGE_ORDER.index(stop_after) >= STAGE_ORDER.index("creative")
    ask_images = STAGE_ORDER.index(stop_after) >= STAGE_ORDER.index("images")

    num_themes = cli_themes if cli_themes is not None else settings.num_visual_themes
    total_images = cli_images if cli_images is not None else settings.total_images_per_product

    if interactive:
        if cli_themes is None and ask_themes:
            default_label = str(num_themes) if num_themes is not None else "2-3 auto"
            num_themes = _prompt_positive_int(
                f"How many visual themes per product? [Enter for {default_label}]: ",
                num_themes,
            )
        if cli_images is None and ask_images:
            entered = _prompt_positive_int(
                f"How many total images per product? [Enter for {total_images}]: ",
                total_images,
            )
            total_images = entered if entered is not None else total_images

    if num_themes is not None and num_themes < 1:
        raise ValueError(f"--themes must be >= 1, got {num_themes}")
    if total_images < 1:
        raise ValueError(f"--images must be >= 1, got {total_images}")
    if ask_images and num_themes is not None and total_images < num_themes:
        raise ValueError(
            f"--images ({total_images}) must be >= --themes ({num_themes}) "
            "so every theme gets at least 1 image."
        )
    return num_themes, total_images


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def _print_summary(results: list[ProductRunResult], total_urls: int, elapsed: float, out_path: Path) -> None:
    print(f"\n{'=' * 70}\nBATCH SUMMARY\n{'=' * 70}")

    ok = [r for r in results if r.ok]
    blocked = [r for r in results if r.status == "blocked"]
    failed = [r for r in results if r.status == "failed"]
    not_reached = total_urls - len(results)

    print(f"Processed:   {len(results)}/{total_urls}")
    print(f"Succeeded:   {len(ok)}")
    print(f"Blocked:     {len(blocked)}")
    print(f"Failed:      {len(failed)}")
    if not_reached:
        print(f"Not reached: {not_reached} (interrupted)")
    print(f"Wall clock:  {_fmt_duration(elapsed)}")
    if ok:
        print(f"Mean/product: {_fmt_duration(sum(r.total_elapsed_seconds for r in ok) / len(ok))}")
    print(f"Images:      {sum(r.total_images for r in results)}")

    if blocked:
        print("\nBlocked by guardrails (not pipeline failures):")
        for r in blocked:
            print(f"  [{r.guardrail_blocked_by}] {r.url}")
            print(f"      {(r.guardrail_reason or '')[:160]}")

    if failed:
        print("\nFailures:")
        for r in failed:
            print(f"  [{r.failed_stage}] {r.url}")
            print(f"      {(r.error or '')[:160]}")

    flagged = [r for r in ok if r.selection_flags]
    if flagged:
        print(
            f"\n⚠ {len(flagged)} product(s) had at least one theme selected below "
            f"Agent 5's score threshold - worth eyeballing before committing "
            f"video time to them:"
        )
        for r in flagged:
            print(f"  {r.url}  ({len(r.selection_flags)} theme(s))")

    print(f"\nManifest: {out_path}")
    if ok:
        print(
            "Next:\n"
            f"  python scripts/review.py {out_path}\n"
            "  python scripts/generate_videos.py --from-results "
            f"{out_path} --approvals <approvals.csv>"
        )


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run products through Agents 1-5 (stops before Video Generation)"
    )
    parser.add_argument(
        "source",
        help="Path to a CSV of product URLs (header with a 'url' column, or one URL per line), or a single URL",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Manifest CSV path (default: outputs/batch_results_<timestamp>.csv)",
    )
    parser.add_argument(
        "--stop-after",
        default="selection",
        choices=[s for s in STAGE_ORDER if s != "videos"],
        help="Stop each product after this stage (default: selection)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoints for every URL in the batch and recompute from scratch",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each stage's full JSON output (noisy - intended for a one-URL run)",
    )
    parser.add_argument(
        "--high",
        action="append",
        default=[],
        metavar="URL_OR_FILE",
        help="Process this URL (or every URL in this file) first. Repeatable. "
        "Only affects URLs that are already in the batch.",
    )
    parser.add_argument(
        "--themes",
        type=int,
        default=None,
        help="Exact number of visual themes per product (prompts interactively if omitted on a terminal)",
    )
    parser.add_argument(
        "--images",
        type=int,
        default=None,
        help=f"Total images per product split evenly across themes (default: {settings.total_images_per_product}; prompts interactively if omitted on a terminal)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=settings.max_concurrent_products,
        help=(
            "Products in flight at once (default: %(default)s). Only one of them "
            "can hold the GPU at a time; the rest overlap scrape/cloud work. "
            "Use 1 for strictly sequential behavior."
        ),
    )
    args = parser.parse_args()
    concurrency = max(1, args.concurrency)
    if concurrency != args.concurrency:
        print(f"⚠ --concurrency {args.concurrency} is invalid; using 1.", file=sys.stderr)

    try:
        requests = read_requests(args.source, PROJECT_ROOT)
        high_urls = read_high_urls(args.high, PROJECT_ROOT)
    except (ValueError, FileNotFoundError) as exc:
        # A bad priority value or a missing --high file fails here, not hours into a run.
        parser.error(str(exc))
    if not requests:
        print(f"No URLs found in {args.source}", file=sys.stderr)
        sys.exit(1)
    requests, unmatched = mark_high(requests, high_urls)
    if unmatched:
        print(f"⚠ {len(unmatched)} --high URL(s) are not in this batch and were ignored:", file=sys.stderr)
        for u in unmatched:
            print(f"    {u}", file=sys.stderr)
    requests = sort_by_priority(requests)

    try:
        num_themes, total_images = _resolve_themes_and_images(
            args.themes,
            args.images,
            args.stop_after,
            interactive=sys.stdin.isatty(),
        )
    except ValueError as exc:
        parser.error(str(exc))

    out_path = Path(args.out) if args.out else default_manifest_path(PROJECT_ROOT, "batch")

    print(
        f"{describe(requests)} to process, through stage '{args.stop_after}' "
        f"({concurrency} in flight)."
    )
    if STAGE_ORDER.index(args.stop_after) >= STAGE_ORDER.index("images"):
        if num_themes is not None:
            split = distribute_total(total_images, num_themes)
            print(f"Image split: {total_images} images across {num_themes} theme(s) -> {split}")
        else:
            print(f"Image budget: {total_images} images/product split evenly across generated themes (2-3 auto)")
    print(obs.startup_check())
    print(f"Manifest: {out_path}\n")

    # One slot per in-flight product. This bounds Playwright/browser memory and
    # outstanding cloud requests; the GPU itself is separately serialised by
    # gpu_manager, so N products can be "in flight" while only one uses the card.
    results: list[ProductRunResult | None] = [None] * len(requests)
    batch_start = time.perf_counter()

    async def run_one(index: int, req, manifest: ManifestWriter, checkpointer) -> None:
        url = req.url
        prefix = f"[{index}/{len(requests)}] "
        tag = "" if req.priority.label == "normal" else f"  [{req.priority.label}]"
        async with semaphore:
            print(f"{prefix}{url}{tag}", flush=True)
            result = await run_product(
                url,
                stop_after=args.stop_after,
                fresh=args.fresh,
                checkpointer=checkpointer,
                verbose=args.verbose,
                prefix=prefix,
                run_label="batch",
                session_id=out_path.stem,
                priority=req.priority.label,
                num_themes=num_themes,
                total_images=total_images,
            )

            # Manifest writes are locked internally, so concurrent completions
            # cannot interleave a row or a flush.
            await manifest.write(result)
            results[index - 1] = result

            if result.ok:
                print(
                    f"{prefix}✓ {result.stage_reached} in "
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

    # One AsyncSqliteSaver for the whole batch rather than one per product: all
    # products share the connection, and open_checkpointer enables WAL so their
    # concurrent checkpoint reads/writes queue instead of failing with
    # "database is locked".
    semaphore = asyncio.Semaphore(concurrency)
    try:
        with ManifestWriter(out_path) as manifest:
            async with open_checkpointer(LANGGRAPH_CHECKPOINT_DB) as checkpointer:
                await asyncio.gather(
                    *(run_one(i, req, manifest, checkpointer) for i, req in enumerate(requests, start=1))
                )
    except KeyboardInterrupt:
        # Everything finished so far is already on disk (checkpoints) and
        # in the manifest (flushed per row), so an interrupt is a pause,
        # not a loss - re-running the same command picks up where this
        # stopped at checkpoint-hit cost for the rows already done.
        print("\n\nInterrupted. Completed rows are checkpointed and in the manifest.", flush=True)
    finally:
        # End of run: the GPU queue is empty, so release both runtimes' VRAM.
        # No-op when the queue is somehow still busy or the layer is disabled.
        await get_gpu_manager().flush_if_idle()

    completed = [r for r in results if r is not None]
    _print_summary(completed, len(requests), time.perf_counter() - batch_start, out_path)


if __name__ == "__main__":
    asyncio.run(main())
