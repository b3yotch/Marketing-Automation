"""
Shared stage runner for one product URL - the single place the six-stage
sequence is expressed, called by both entry points (`run_batch.py`,
`generate_videos.py`).

Factored out of scripts/test_full_pipeline_live.py for one specific reason
rather than general tidiness: that script is built to be a *terminal*
process. It prints every stage's full JSON, and it calls `sys.exit(1)` the
moment any stage fails. Both behaviors are correct for a one-URL live test
and both are fatal for a batch - row 12 failing to scrape would kill rows
13-50, and fifty full JSON dumps is not output anyone reads.

So this module is the same sequence with those two properties inverted:

- **Returns instead of exiting.** Every failure path produces a
  `ProductRunResult` with `status="failed"` and the stage that failed,
  handed back to the caller to record and move on. Nothing here calls
  `sys.exit`, and nothing raises past `run_product` except genuinely
  unexpected errors (which are caught at the top level and recorded the
  same way, so a caller looping over 50 URLs never has to defend itself).
- **Quiet by default.** One compact line per stage rather than the full
  model dump; `verbose=True` restores the per-stage JSON for single-URL
  debugging.

It deliberately adds NO persistence of its own. Both existing checkpoint
mechanisms are used exactly as `test_full_pipeline_live.py` uses them
(flat JSON via `app.core.checkpoint` for stages 1/2/3/5, LangGraph's own
checkpointer for 4/6 via `run_checkpointed`), which is what makes
`stop_after` cheap: a URL already taken through Agent 5 by a batch run and
then handed to `generate_videos.py` hits five checkpoints and only pays
for Agent 6. Resume is not a feature this module implements - it's a
property it inherits by not getting in the way of one that already exists.

`stop_after` defaults to "selection", not "videos", because that is now
the normal end of the pipeline: video generation is a separate, opt-in
second pass (~15-28 min/product on the target hardware) run against a
chosen subset, not something a bulk run should ever decide to spend on by
itself.

Guardrails (`research_agent/guardrails.py`) run as a gate between Stage 1
and Stage 2, never as a seventh stage: a product that fails page validity
or Llama Guard is reported with `status="blocked"` and never reaches
Creative Strategy, Prompt Generation, Image Generation, or video. The
verdict is checkpointed like the stages around it, so a resumed batch
doesn't re-pay for a repeated Llama Guard call - but a `guard_error`
(Ollama unreachable, unparseable verdict) is deliberately NOT persisted,
because that's an infrastructure failure worth retrying on the next run
rather than a property of the product.

The `checkpointer` parameter exists so a batch can open ONE AsyncSqliteSaver
connection across all rows instead of opening and closing one per product.
Passing None keeps the original behavior (open one for this product,
close it on the way out) and is what a single-URL caller should do.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.agents.research_agent.graph import research_extraction_graph
from app.agents.research_agent.guardrails import GuardrailResult, check_guardrails
from app.agents.research_agent.nodes import scrape_node
from app.agents.research_agent.schema import ProductResearch
from app.agents.creative_strategy_agent.graph import creative_strategy_graph
from app.agents.creative_strategy_agent.schema import CreativeDirection
from app.agents.prompt_gen_agent.graph import prompt_gen_graph
from app.agents.prompt_gen_agent.schema import PromptGenerationOutput
from app.agents.image_generation.graph import build_graph as build_image_generation_graph
from app.agents.image_selection_agent.graph import image_selection_graph
from app.agents.image_selection_agent.schema import ImageSelectionOutput
from app.agents.video_generation.graph import build_graph as build_video_generation_graph
from app.agents.image_generation.utils import slugify_url
from app.core.checkpoint import clear_checkpoints, load_stage, save_stage
from app.core.gpu_manager import get_gpu_manager
from app.core.priority import parse_priority
from app.core.langgraph_checkpoint import is_complete, run_checkpointed
from observability import observability as obs

LANGGRAPH_CHECKPOINT_DB = "outputs/checkpoints/langgraph_checkpoints.db"

# Every Pydantic schema that a LangGraph state dict hands to the
# checkpointer for msgpack serialization. Without this, AsyncSqliteSaver
# deserializes them anyway today but warns that a future LangGraph version
# will refuse to - at which point every existing images/videos checkpoint
# becomes unreadable until this list exists. Add a new state-carried schema
# here the same day it's introduced, not when the warning reappears.
ALLOWED_MSGPACK_MODULES = [
    ("app.agents.prompt_gen_agent.schema", "PromptGenerationOutput"),
    ("app.agents.image_generation.schema", "ThemeGenerationResult"),
    ("app.agents.image_generation.schema", "ImageGenerationOutput"),
    ("app.agents.image_selection_agent.schema", "ImageSelectionOutput"),
    ("app.agents.video_generation.schema", "ThemeVideoResult"),
    ("app.agents.video_generation.schema", "VideoGenerationOutput"),
]


def build_checkpoint_serde() -> JsonPlusSerializer:
    """Shared serde so run_batch.py, generate_videos.py, and this module's
    own fallback checkpointer all allow-list the same set of types."""
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


@asynccontextmanager
async def open_checkpointer(db_path: str) -> Any:
    """
    Equivalent to `AsyncSqliteSaver.from_conn_string(db_path)`, except the
    installed langgraph-checkpoint-sqlite (3.1.1)'s `from_conn_string` does
    not forward a `serde` argument to the saver it constructs - it always
    builds one with the default serializer, silently discarding any serde
    you'd want to pass. The constructor itself (`AsyncSqliteSaver(conn,
    serde=...)`) takes one fine; `from_conn_string` just doesn't plumb it
    through. So this opens the same aiosqlite connection `from_conn_string`
    would and constructs the saver directly. No explicit `.setup()` call is
    needed - every read/write method calls it lazily on first use, which is
    also how `from_conn_string`'s own callers get away without one.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(db_path) as conn:
        # Several products may be writing/reading this one file concurrently.
        # WAL lets readers proceed while a writer holds the write lock, and the
        # busy timeout turns the remaining short write/write collision into a
        # wait instead of an immediate "database is locked" error. aiosqlite
        # serialises operations on this connection, so concurrent tasks sharing
        # the saver queue behind each other rather than racing the socket.
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA busy_timeout=5000")
        await conn.commit()
        yield AsyncSqliteSaver(conn, serde=build_checkpoint_serde())

# Ordered so `stop_after` can be compared positionally rather than with a
# chain of if/elif - also what tells us whether a LangGraph checkpointer
# connection is needed at all for this run (stages 4 and 6 use it; 1/2/3/5
# don't, and opening a db connection for a --stop-after prompts run would
# be holding something open that never gets touched).
STAGE_ORDER = ["research", "creative", "prompts", "images", "selection", "videos"]


@dataclass
class ProductRunResult:
    """
    Everything a caller needs to write one manifest row, plus the stage
    payloads themselves for callers that want to print or re-serialize them.

    `stage_reached` is the last stage that COMPLETED, which on a failed run
    is the stage before the one that broke - `failed_stage` carries the one
    that actually broke. On a successful run `failed_stage` is None and
    `stage_reached` equals whatever `stop_after` asked for.
    """

    url: str
    status: str = "ok"  # "ok" | "failed" | "blocked" (failed a guardrail)
    stage_reached: str = "-"
    failed_stage: str | None = None
    error: str | None = None
    guardrail_blocked_by: str | None = None  # "invalid_page" | "unsafe" | "guard_error"
    guardrail_reason: str | None = None
    trace_id: str | None = None  # Langfuse trace id - None when tracing isn't configured

    elapsed: dict[str, float] = field(default_factory=dict)
    total_elapsed_seconds: float = 0.0

    themes_expected: int | None = None
    themes_completed: int | None = None
    total_images: int = 0
    selection_flags: list[str] = field(default_factory=list)
    videos_generated: int | None = None
    images_kept: int | None = None  # themes with a selected image (Agent 5) - observability only
    priority: str = "normal"        # high | normal | low - queue order, set by the caller

    research: Any = None
    creative: Any = None
    prompts: Any = None
    images: Any = None
    selection: Any = None
    videos: Any = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def themes_fraction(self) -> str:
        """'2/3' for the manifest - partial theme failures without opening any JSON."""
        if self.themes_completed is None or self.themes_expected is None:
            return "-"
        return f"{self.themes_completed}/{self.themes_expected}"


def _needs_langgraph(stop_after: str) -> bool:
    return STAGE_ORDER.index(stop_after) >= STAGE_ORDER.index("images")


def _should_run(stage: str, stop_after: str) -> bool:
    return STAGE_ORDER.index(stage) <= STAGE_ORDER.index(stop_after)


def _fail(result: ProductRunResult, stage: str, error: Any, t_start: float, trace: Any = None) -> ProductRunResult:
    result.status = "failed"
    result.failed_stage = stage
    result.error = str(error) if error else f"{stage} produced no output and no error message"
    result.total_elapsed_seconds = time.perf_counter() - t_start

    # Stage-level elapsed for the failed stage isn't always in result.elapsed
    # (an exception raised before that stage finished never gets to write
    # it) - fall back to "time since the whole product started" rather than
    # leave the span with no duration at all. Imprecise for a failure deep
    # into a multi-stage run, honest enough for a failure in stage 1.
    stage_elapsed = result.elapsed.get(stage, result.total_elapsed_seconds)
    obs.log_stage(trace, stage, ok=False, elapsed_seconds=stage_elapsed, error=result.error)
    obs.finish_trace(
        trace,
        status="failed",
        stage_reached=stage,
        selection_flag_count=len(result.selection_flags),
        images_kept=result.images_kept,
    )
    obs.flush()
    return result


def _finish(result: ProductRunResult, t_start: float, trace: Any = None) -> ProductRunResult:
    result.total_elapsed_seconds = time.perf_counter() - t_start
    obs.finish_trace(
        trace,
        status="ok",
        stage_reached=result.stage_reached,
        selection_flag_count=len(result.selection_flags),
        images_kept=result.images_kept,
    )
    obs.flush()
    return result


def _try_load(url: str, stage: str, schema, resume: bool):
    """Flat-JSON checkpoint load for stages 1/2/3/5. Returns (data, metadata) or None."""
    if not resume:
        return None
    loaded = load_stage(url, stage, schema)
    if loaded is None:
        return None
    return loaded


async def run_product(
    url: str,
    *,
    stop_after: str = "selection",
    fresh: bool = False,
    checkpointer: Any = None,
    verbose: bool = False,
    prefix: str = "",
    run_label: str = "batch",
    session_id: str | None = None,
    priority: str = "normal",
    theme_allowlist: list[str] | None = None,
    theme_overrides: dict[str, str] | None = None,
    num_themes: int | None = None,
    total_images: int | None = None,
) -> ProductRunResult:
    """
    Runs stages 1..`stop_after` for one URL and returns what happened.

    Never raises for a stage failure and never calls sys.exit - see the
    module docstring. `prefix` is prepended to every progress line so a
    batch can tag output with '[12/50] '. `run_label` ("batch" | "video")
    tags the Langfuse trace so the two commands' runs are distinguishable
    in Langfuse's UI/filters - it has no effect when tracing isn't
    configured. `session_id` groups the traces of one command invocation
    into a Langfuse session (the scripts pass the manifest's file stem).
    `priority` ("high" / "normal" / "low") is recorded on the result and the
    trace and orders this product's GPU stages against others waiting for the
    GPU (see app/core/priority.py); it never changes what runs.
    `theme_allowlist` / `theme_overrides` carry observability/review.py's
    per-theme decisions into Agent 6 through the graph config: a setting
    absent from the allowlist is skipped (its image was rejected), and an
    override replaces Agent 5's pick with the image the reviewer chose.
    Both are keyed by source_setting; None/{} means "no review, use Agent 5
    for every theme".
    """
    if stop_after not in STAGE_ORDER:
        raise ValueError(f"stop_after must be one of {STAGE_ORDER}, got {stop_after!r}")

    effective_themes = num_themes if num_themes is not None else settings.num_visual_themes
    effective_images = total_images if total_images is not None else settings.total_images_per_product
    if effective_themes is not None and effective_themes < 1:
        raise ValueError(f"num_themes must be >= 1, got {effective_themes!r}")
    if effective_images < 1:
        raise ValueError(f"total_images must be >= 1, got {effective_images!r}")
    if effective_themes is not None and effective_images < effective_themes:
        raise ValueError(
            f"total_images ({effective_images}) must be >= num_themes ({effective_themes}) "
            "so every theme gets at least 1 image."
        )

    prio = parse_priority(priority, strict=False)
    result = ProductRunResult(url=url, priority=prio.label)
    resume = not fresh
    t_start = time.perf_counter()

    # Defined before the try block so the outer except (line ~450) can
    # reference it even if something fails before a single stage runs -
    # obs.start_trace() never raises (it catches internally), so this
    # assignment itself can't be the thing that fails.
    trace = obs.start_trace(
        url, run_label, session_id=session_id, product=slugify_url(url), priority=prio.label
    )
    result.trace_id = obs.trace_id(trace)
    gpu = get_gpu_manager()  # one lease per GPU stage; checkpoint hits never take one

    def log(msg: str) -> None:
        print(f"{prefix}{msg}", flush=True)

    def dump(obj) -> None:
        if verbose:
            print(obj.model_dump_json(indent=2), flush=True)

    try:
        if fresh:
            clear_checkpoints(url)

        async with AsyncExitStack() as stack:
            lg_checkpointer = checkpointer
            if lg_checkpointer is None and _needs_langgraph(stop_after):
                lg_checkpointer = await stack.enter_async_context(
                    open_checkpointer(LANGGRAPH_CHECKPOINT_DB)
                )

            if fresh and lg_checkpointer is not None:
                await lg_checkpointer.adelete_thread(f"images:{slugify_url(url)}")
                await lg_checkpointer.adelete_thread(f"videos:{slugify_url(url)}")

            # ---- Stage 1: Product Research ----------------------------------
            cached = _try_load(url, "research", ProductResearch, resume)
            if cached:
                research, meta = cached
                result.elapsed["research"] = meta.get("elapsed_seconds", 0.0)
                log("  research   ↺ checkpoint")
                obs.log_stage(trace, "research", ok=True, elapsed_seconds=0.0, cached=True)
            else:
                # -- Stage 1a: scrape (Playwright, CPU/network; NO GPU lease) --
                # Deliberately outside the GPU slot so several products can
                # scrape concurrently while one of them uses the card.
                obs.begin_stage(trace, "research_scrape")
                t_scrape = time.perf_counter()
                try:
                    scraped_state = await scrape_node({"url": url, "retries": 0})
                except Exception as exc:
                    scrape_elapsed = time.perf_counter() - t_scrape
                    result.elapsed["research"] = scrape_elapsed
                    obs.log_stage(
                        trace, "research_scrape", ok=False,
                        elapsed_seconds=scrape_elapsed, error=str(exc),
                    )
                    return _fail(result, "research", exc, t_start, trace)
                scrape_elapsed = time.perf_counter() - t_scrape
                if scraped_state.get("error"):
                    result.elapsed["research"] = scrape_elapsed
                    obs.log_stage(
                        trace, "research_scrape", ok=False,
                        elapsed_seconds=scrape_elapsed, error=scraped_state["error"],
                    )
                    return _fail(result, "research", scraped_state["error"], t_start, trace)
                obs.log_stage(
                    trace, "research_scrape", ok=True, elapsed_seconds=scrape_elapsed
                )
                log(f"  scrape     ✓ {scrape_elapsed:.1f}s")

                # -- Stage 1b: extraction (Ollama; one lease for the whole
                # validate -> bump_retry -> extract loop, so a retry never
                # races another product for the model) --
                async with gpu.lease("ollama", stage="research", priority=prio) as lease:
                    obs.begin_stage(trace, "research")
                    obs.set_stage_meta(trace, "research", **lease.meta())
                    t = time.perf_counter()
                    try:
                        r = await research_extraction_graph.ainvoke(
                            {"url": url, "retries": 0, "scraped": scraped_state["scraped"]}
                        )
                    except Exception as exc:
                        result.elapsed["research"] = scrape_elapsed + (time.perf_counter() - t)
                        return _fail(result, "research", exc, t_start, trace)
                    extract_elapsed = time.perf_counter() - t
                    result.elapsed["research"] = scrape_elapsed + extract_elapsed

                    if r.get("error") or not r.get("research"):
                        return _fail(result, "research", r.get("error"), t_start, trace)

                    research = r["research"]
                    save_stage(
                        url, "research", research,
                        elapsed_seconds=result.elapsed["research"],
                        retries=r.get("retries", 0),
                    )
                    log(f"  research   ✓ {result.elapsed['research']:.1f}s")
                    obs.log_stage(
                        trace, "research", ok=True, elapsed_seconds=result.elapsed["research"]
                    )

            result.research = research
            result.stage_reached = "research"
            dump(research)
            if not _should_run("creative", stop_after):
                return _finish(result, t_start, trace)

            # ---- Guardrails: gate between Research and Creative --------------
            # Not a stage in STAGE_ORDER - nothing downstream can be reached
            # without passing this, and stop_after="research" legitimately
            # skips it (no point spending a model call when creative won't
            # run). Checkpointed on its own so a resumed batch doesn't call
            # Llama Guard twice for the same product.
            cached = _try_load(url, "guardrails", GuardrailResult, resume)
            if cached:
                guard, meta = cached
                result.elapsed["guardrails"] = meta.get("elapsed_seconds", 0.0)
                log("  guardrails ↺ checkpoint")
                obs.log_stage(
                    trace, "guardrails", ok=guard.passed, elapsed_seconds=0.0,
                    cached=True, error=guard.reason,
                )
            else:
                async with gpu.lease("ollama", stage="guardrails", priority=prio) as lease:
                    obs.begin_stage(trace, "guardrails")
                    obs.set_stage_meta(trace, "guardrails", **lease.meta())
                    t = time.perf_counter()
                    try:
                        guard = await check_guardrails(research)
                    except Exception as exc:
                        # check_guardrails only catches its own LlamaGuardError;
                        # an Ollama outage (ConnectionError/ResponseError) would
                        # otherwise escape to the outer handler and be reported
                        # as an "unexpected" pipeline failure. Fail closed here
                        # instead, and don't checkpoint it - see below.
                        guard = GuardrailResult(
                            source_url=url,
                            passed=False,
                            blocked_by="guard_error",
                            reason=f"Guardrail check could not run, failing closed: {exc}",
                        )
                    result.elapsed["guardrails"] = time.perf_counter() - t

                    if guard.blocked_by != "guard_error":
                        # A real verdict (pass, invalid page, or unsafe) is a
                        # property of this product and safe to resume against.
                        # An infrastructure error is not - caching it would keep
                        # blocking the product on every later run until --fresh.
                        save_stage(
                            url, "guardrails", guard,
                            elapsed_seconds=result.elapsed["guardrails"],
                        )

                    log(
                        "  guardrails ✓"
                        if guard.passed
                        else f"  guardrails ✗ {guard.blocked_by}: {guard.reason}"
                    )
                    obs.log_stage(
                        trace, "guardrails", ok=guard.passed,
                        elapsed_seconds=result.elapsed["guardrails"],
                        error=guard.reason,
                        extra={"blocked_by": guard.blocked_by},
                    )

            result.guardrail_blocked_by = guard.blocked_by
            result.guardrail_reason = guard.reason
            if not guard.passed:
                # A guardrail rejection is an expected outcome, not a broken
                # stage: report it as "blocked" so the manifest/summary can
                # tell "this product was unsuitable" apart from "this run
                # broke", and stop without touching any later stage.
                result.status = "blocked"
                result.stage_reached = "research"
                result.error = guard.reason
                result.total_elapsed_seconds = time.perf_counter() - t_start
                obs.finish_trace(trace, status="blocked", stage_reached="research")
                obs.flush()
                return result

            # ---- Stage 2: Creative Strategy ---------------------------------
            cached = _try_load(url, "creative", CreativeDirection, resume)
            if cached:
                creative, meta = cached
                result.elapsed["creative"] = meta.get("elapsed_seconds", 0.0)
                log("  creative   ↺ checkpoint")
                obs.log_stage(trace, "creative", ok=True, elapsed_seconds=0.0, cached=True)
            else:
                obs.begin_stage(trace, "creative")
                t = time.perf_counter()
                try:
                    c = await creative_strategy_graph.ainvoke(
                        {"research": research, "num_themes": effective_themes, "retries": 0}
                    )
                except Exception as exc:
                    return _fail(result, "creative", exc, t_start, trace)
                result.elapsed["creative"] = time.perf_counter() - t

                if c.get("error") or not c.get("creative"):
                    return _fail(result, "creative", c.get("error"), t_start, trace)

                creative = c["creative"]
                save_stage(
                    url, "creative", creative,
                    elapsed_seconds=result.elapsed["creative"],
                    retries=c.get("retries", 0),
                    model_used=c.get("model_used"),
                )
                log(f"  creative   ✓ {result.elapsed['creative']:.1f}s")
                obs.log_stage(
                    trace, "creative", ok=True, elapsed_seconds=result.elapsed["creative"],
                    extra={"model_used": c.get("model_used")},
                )

            result.creative = creative
            result.stage_reached = "creative"
            dump(creative)
            if not _should_run("prompts", stop_after):
                return _finish(result, t_start, trace)

            # ---- Stage 3: Prompt Generation ---------------------------------
            cached = _try_load(url, "prompts", PromptGenerationOutput, resume)
            if cached:
                prompts, meta = cached
                result.elapsed["prompts"] = meta.get("elapsed_seconds", 0.0)
                log("  prompts    ↺ checkpoint")
                obs.log_stage(trace, "prompts", ok=True, elapsed_seconds=0.0, cached=True)
            else:
                obs.begin_stage(trace, "prompts")
                t = time.perf_counter()
                try:
                    p = await prompt_gen_graph.ainvoke(
                        {"creative": creative, "research": research, "retries": 0}
                    )
                except Exception as exc:
                    return _fail(result, "prompts", exc, t_start, trace)
                result.elapsed["prompts"] = time.perf_counter() - t

                if p.get("error") or not p.get("prompts"):
                    return _fail(result, "prompts", p.get("error"), t_start, trace)

                prompts = p["prompts"]
                save_stage(
                    url, "prompts", prompts,
                    elapsed_seconds=result.elapsed["prompts"],
                    retries=p.get("retries", 0),
                    model_used=p.get("model_used"),
                )
                log(f"  prompts    ✓ {result.elapsed['prompts']:.1f}s")
                obs.log_stage(
                    trace, "prompts", ok=True, elapsed_seconds=result.elapsed["prompts"],
                    extra={"model_used": p.get("model_used")},
                )

            result.prompts = prompts
            result.stage_reached = "prompts"
            result.themes_expected = len(prompts.prompt_sets)
            dump(prompts)
            if not _should_run("images", stop_after):
                return _finish(result, t_start, trace)

            # ---- Stage 4: Image Generation ----------------------------------
            image_graph = build_image_generation_graph(checkpointer=lg_checkpointer)
            image_config = {"configurable": {"thread_id": f"images:{slugify_url(url)}"}}

            # A finished LangGraph thread is a pure checkpoint hit: run_checkpointed()
            # will not touch ComfyUI, so it must not take the GPU slot either.
            skip_gpu = await is_complete(image_graph, image_config, "images")
            async with gpu.lease("comfyui", stage="images", skip=skip_gpu, priority=prio) as lease:
                obs.begin_stage(trace, "images")
                obs.set_stage_meta(trace, "images", **lease.meta())
                t = time.perf_counter()
                try:
                    img = await run_checkpointed(
                        image_graph,
                        image_config,
                        {"prompts": prompts, "total_images": effective_images, "retries": 0},
                        "images",
                    )
                except Exception as exc:
                    return _fail(result, "images", exc, t_start, trace)
                result.elapsed["images"] = time.perf_counter() - t

                if img.get("error") and not img.get("images"):
                    return _fail(result, "images", img.get("error"), t_start, trace)
                if not img.get("images"):
                    return _fail(result, "images", None, t_start, trace)

                images = img["images"]
                result.images = images
                result.stage_reached = "images"
                result.themes_completed = len(images.theme_results)
                result.total_images = sum(len(th.images) for th in images.theme_results)
                log(
                    f"  images     ✓ {result.elapsed['images']:.1f}s "
                    f"({result.total_images} images, themes {result.themes_fraction})"
                )
                obs.log_stage(
                    trace, "images", ok=True, elapsed_seconds=result.elapsed["images"],
                    extra={"total_images": result.total_images, "themes": result.themes_fraction},
                )
            dump(images)
            if not _should_run("selection", stop_after):
                return _finish(result, t_start, trace)

            # ---- Stage 5: Image Selection (Critic) --------------------------
            cached = _try_load(url, "selection", ImageSelectionOutput, resume)
            if cached:
                selection, meta = cached
                result.elapsed["selection"] = meta.get("elapsed_seconds", 0.0)
                log("  selection  ↺ checkpoint")
                obs.log_stage(trace, "selection", ok=True, elapsed_seconds=0.0, cached=True)
            else:
                async with gpu.lease("ollama", stage="selection", priority=prio) as lease:
                    obs.begin_stage(trace, "selection")
                    obs.set_stage_meta(trace, "selection", **lease.meta())
                    t = time.perf_counter()
                    try:
                        s = await image_selection_graph.ainvoke(
                            {
                                "images": images,
                                "research": research,
                                "prompts": prompts,
                                "retries": 0,
                            }
                        )
                    except Exception as exc:
                        return _fail(result, "selection", exc, t_start, trace)
                    result.elapsed["selection"] = time.perf_counter() - t

                    if s.get("error") or not s.get("selection"):
                        return _fail(result, "selection", s.get("error"), t_start, trace)

                    selection = s["selection"]
                    save_stage(url, "selection", selection, elapsed_seconds=result.elapsed["selection"])
                    log(f"  selection  ✓ {result.elapsed['selection']:.1f}s")
                    obs.log_stage(
                        trace, "selection", ok=True, elapsed_seconds=result.elapsed["selection"]
                    )

            result.selection = selection
            result.stage_reached = "selection"
            result.selection_flags = [
                th.source_setting
                for th in selection.theme_results
                if th.status == "selected_below_threshold"
            ]
            result.images_kept = sum(1 for th in selection.theme_results if th.selected_local_path)
            if result.selection_flags:
                log(f"  ⚠ {len(result.selection_flags)} theme(s) selected below threshold")
            dump(selection)
            if not _should_run("videos", stop_after):
                return _finish(result, t_start, trace)

            # ---- Stage 6: Video Generation ----------------------------------
            video_graph = build_video_generation_graph(checkpointer=lg_checkpointer)
            # Review decisions go in the config, not the state: config is
            # applied on every invoke, including the ainvoke(None) a resumed
            # thread uses, so a per-theme decision still takes effect when
            # the theme loop continues mid-product.
            video_config = {
                "configurable": {
                    "thread_id": f"videos:{slugify_url(url)}",
                    "theme_allowlist": theme_allowlist,
                    "theme_overrides": theme_overrides or {},
                }
            }

            skip_gpu = await is_complete(video_graph, video_config, "videos")
            async with gpu.lease("comfyui", stage="videos", skip=skip_gpu, priority=prio) as lease:
                obs.begin_stage(trace, "videos")
                obs.set_stage_meta(trace, "videos", **lease.meta())
                t = time.perf_counter()
                try:
                    v = await run_checkpointed(
                        video_graph,
                        video_config,
                        {
                            "prompts": prompts,
                            "selection": selection,
                            "retries": 0,
                        },
                        "videos",
                    )
                except Exception as exc:
                    return _fail(result, "videos", exc, t_start, trace)
                result.elapsed["videos"] = time.perf_counter() - t

                if v.get("error") and not v.get("videos"):
                    return _fail(result, "videos", v.get("error"), t_start, trace)
                if not v.get("videos"):
                    return _fail(result, "videos", None, t_start, trace)

                videos = v["videos"]
                result.videos = videos
                result.stage_reached = "videos"
                result.videos_generated = len(
                    [th for th in videos.theme_results if th.status == "success"]
                )
                log(
                    f"  videos     ✓ {result.elapsed['videos']:.1f}s "
                    f"({result.videos_generated} video(s))"
                )
                obs.log_stage(
                    trace, "videos", ok=True, elapsed_seconds=result.elapsed["videos"],
                    extra={"videos_generated": result.videos_generated},
                )
            dump(videos)
            return _finish(result, t_start, trace)

    except asyncio.CancelledError:
        # Ctrl-C reaches here as a cancel, which `except Exception` does not
        # catch. Close the trace so the interrupted stage (and its finished
        # ComfyUI jobs) are exported instead of silently lost, then let the
        # cancel continue exactly as before.
        obs.abort_trace(trace, "interrupted")
        raise
    except Exception as exc:
        # Backstop for anything outside a stage guard (checkpointer setup,
        # a checkpoint file that won't deserialize, disk full mid-save).
        # A batch caller must never have to wrap this call in its own
        # try/except to survive one bad row.
        return _fail(result, result.failed_stage or "unexpected", exc, t_start, trace)


async def clear_all_checkpoints(url: str) -> None:
    """Clears both mechanisms for a URL - JSON checkpoints and both LangGraph threads."""
    clear_checkpoints(url)
    async with open_checkpointer(LANGGRAPH_CHECKPOINT_DB) as cp:
        await cp.adelete_thread(f"images:{slugify_url(url)}")
        await cp.adelete_thread(f"videos:{slugify_url(url)}")
