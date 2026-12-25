from __future__ import annotations

import asyncio
import logging
import re

from app.core.config import settings
from app.core.llm import LLMExtractionError, structured_chat_groq
from app.agents.creative_strategy_agent.schema import CreativeDirection
from app.agents.prompt_gen_agent.prompts import SYSTEM_PROMPT, build_user_prompt
from app.agents.prompt_gen_agent.schema import PromptGenerationOutput, ThemePromptSet
from app.agents.prompt_gen_agent.state import PromptGenState
from app.agents.research_agent.schema import ProductResearch

logger = logging.getLogger(__name__)

# ~200 words - rough proxy for the video text encoder's ~226-token ceiling,
# catching an obviously oversized prompt before it silently truncates.
MAX_VIDEO_BASE_PROMPT_CHARS = 1200

# Keep negative additions minimal. Stuffing print/pattern/brand-mark words
# into SDXL negative prompts for solid shirts triggered blank square/circle
# chest-patch artifacts at generation time; solid garments are instead
# described positively as "plain solid unprinted fabric".
_SOLID_PATTERN_EXCLUSIONS = ("watermark", "text", "logo")
_OVERAGGRESSIVE_SOLID_NEGATIVES = frozenset({"graphic print", "pattern", "brand mark"})


def _clean_negative_prompt(negative_prompt: str, research: ProductResearch | None) -> str:
    """Normalize negative prompts for SDXL CLIPTextEncode.

    Strips leading 'no ' prefixes (which act as double negatives inside a
    negative prompt), deduplicates case-insensitively, removes print-box
    terms that trigger chest-patch artifacts on solid garments, and ensures
    baseline clean-ad exclusions are present.
    """
    items: list[str] = []
    seen: set[str] = set()

    is_solid = False
    if research is not None:
        pattern_text = " ".join(
            [
                research.pattern or "",
                research.specifications.get("design", ""),
                research.title or "",
            ]
        ).lower()
        is_solid = "solid" in pattern_text or "plain" in pattern_text

    def add(raw: str) -> None:
        cleaned = re.sub(r"^\s*no\s+", "", raw.strip(), flags=re.IGNORECASE).strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if is_solid and key in _OVERAGGRESSIVE_SOLID_NEGATIVES:
            return
        if key not in seen:
            seen.add(key)
            items.append(cleaned)

    for part in negative_prompt.split(","):
        add(part)

    if is_solid:
        for term in _SOLID_PATTERN_EXCLUSIONS:
            add(term)

    return ", ".join(items)


async def _generate_theme(
    creative: CreativeDirection,
    theme_index: int,
    previous_error: str | None,
    research: ProductResearch | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[ThemePromptSet | None, str | None, str | None]:
    """
    One theme, with the primary/fallback model chain. Returns
    (theme_set, model_used, provider_error).

    Same chain semantics as Creative Strategy's generate_node: a provider
    failure (API error, rate limit, schema validation error) falls through
    to the fallback model immediately and does NOT consume a retry.
    """
    user_prompt = build_user_prompt(
        creative, theme_index, research=research, previous_error=previous_error
    )

    last_error = "No model was attempted"
    models = (settings.prompt_gen_primary_model, settings.prompt_gen_fallback_model)
    for idx, model in enumerate(models):
        try:
            if semaphore is not None:
                async with semaphore:
                    theme_set = await structured_chat_groq(
                        model=model,
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        schema=ThemePromptSet,
                        temperature=settings.prompt_gen_temperature,
                    )
            else:
                theme_set = await structured_chat_groq(
                    model=model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    schema=ThemePromptSet,
                    temperature=settings.prompt_gen_temperature,
                )
        except LLMExtractionError as exc:
            last_error = str(exc)
            if idx < len(models) - 1:
                logger.warning(
                    "Prompt gen theme %d failed on %s (%s); falling back to %s",
                    theme_index + 1,
                    model,
                    exc,
                    models[idx + 1],
                )
            continue

        # Don't trust the model to echo this - it's a traceability key, and
        # we know the right value.
        theme_set.source_setting = creative.visual_themes[theme_index].setting
        theme_set.image_prompt.negative_prompt = _clean_negative_prompt(
            theme_set.image_prompt.negative_prompt, research
        )
        return theme_set, model, None

    return None, None, last_error


async def generate_node(state: PromptGenState) -> PromptGenState:
    """
    Generate prompts for every theme that doesn't have a valid result yet,
    one call per theme, bounded to 2 concurrent calls to avoid bursting
    Groq rate limits and triggering silent fallback to the smaller model.
    """
    creative = state["creative"]
    research = state.get("research")
    theme_sets = dict(state.get("theme_sets", {}))
    theme_models = dict(state.get("theme_models", {}))
    feedback = state.get("theme_feedback", {})

    pending = [i for i in range(len(creative.visual_themes)) if i not in theme_sets]
    sem = asyncio.Semaphore(2)
    results = await asyncio.gather(
        *(
            _generate_theme(creative, i, feedback.get(i), research=research, semaphore=sem)
            for i in pending
        )
    )

    provider_errors: dict[int, str] = {}
    for i, (theme_set, model, err) in zip(pending, results):
        if theme_set is None:
            provider_errors[i] = err or "unknown provider failure"
        else:
            theme_sets[i] = theme_set
            theme_models[i] = model

    return {
        **state,
        "theme_sets": theme_sets,
        "theme_models": theme_models,
        "theme_errors": provider_errors,
        "model_used": ", ".join(sorted(set(theme_models.values()))) or None,
    }


def _theme_problems(theme_set: ThemePromptSet) -> list[str]:
    """Every reason one theme's output isn't good enough, not just the first."""
    problems: list[str] = []
    if not theme_set.image_prompt.positive_prompt.strip():
        problems.append("image_prompt.positive_prompt is empty")
    if not theme_set.video_prompt.base_prompt.strip():
        problems.append("video_prompt.base_prompt is empty")
    if not theme_set.video_prompt.motion_description.strip():
        problems.append("video_prompt.motion_description is empty")
    if len(theme_set.video_prompt.base_prompt) > MAX_VIDEO_BASE_PROMPT_CHARS:
        problems.append(
            f"video_prompt.base_prompt is too long "
            f"({len(theme_set.video_prompt.base_prompt)} chars, likely to truncate)"
        )
    return problems


def validate_node(state: PromptGenState) -> PromptGenState:
    """
    Sanity-check each theme's output. Same low-bar philosophy as Agents 1
    and 2 - catches outright failures (missing theme, empty prompt fields),
    not prompt quality; that judgment belongs to the Review/Critic agent
    once it can look at what generation actually produces.

    A theme that fails validation is removed from theme_sets and its
    specific reason goes into theme_feedback the moment it fails (not just
    once retries are exhausted), so the next generate pass re-calls only
    that theme with something useful to act on. Provider failures
    (theme_errors) are reported in the error message but NOT fed back.
    """
    creative = state["creative"]
    total = len(creative.visual_themes)
    retries = state.get("retries", 0)

    if total == 0:
        return {**state, "prompts": None, "error": "CreativeDirection has no visual_themes to translate"}

    theme_sets = dict(state.get("theme_sets", {}))
    provider_errors = state.get("theme_errors", {})

    feedback: dict[int, str] = {}
    for i in list(theme_sets):
        problems = _theme_problems(theme_sets[i])
        if problems:
            feedback[i] = "; ".join(problems)
            del theme_sets[i]

    missing = [i for i in range(total) if i not in theme_sets]
    if not missing:
        ordered = [theme_sets[i] for i in range(total)]
        output = PromptGenerationOutput(
            source_url=creative.source_url,
            prompt_sets=ordered,
            extraction_confidence=min(ts.extraction_confidence for ts in ordered),
        )
        return {
            **state,
            "theme_sets": theme_sets,
            "theme_errors": {},
            "theme_feedback": {},
            "prompts": output,
            "error": None,
        }

    reason = "; ".join(
        f"theme {i + 1}: {feedback.get(i) or provider_errors.get(i) or 'no output'}"
        for i in missing
    )
    if retries >= settings.max_prompt_gen_retries:
        reason += f" (gave up after {retries} retries)"

    return {
        **state,
        "theme_sets": theme_sets,
        "theme_feedback": feedback,
        "prompts": None,
        "error": reason,
    }


def bump_retry_node(state: PromptGenState) -> PromptGenState:
    """Increments the retry counter, then loops back to generate_node."""
    return {**state, "retries": state.get("retries", 0) + 1}


def route_after_validation(state: PromptGenState) -> str:
    """Conditional edge: retry generation, or stop. validate_node always
    runs first and sets `error` iff any theme is still missing."""
    if not state.get("error"):
        return "done"
    if state.get("retries", 0) >= settings.max_prompt_gen_retries:
        return "done"  # give up, error is already set on state by validate_node
    return "retry"