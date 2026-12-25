from __future__ import annotations

from typing import TypedDict

from app.agents.creative_strategy_agent.schema import CreativeDirection
from app.agents.prompt_gen_agent.schema import PromptGenerationOutput, ThemePromptSet
from app.agents.research_agent.schema import ProductResearch


class PromptGenState(TypedDict, total=False):
    """
    State threaded through the prompt generation subgraph. `total=False`
    because most fields only exist after their producing node has run.

    Carries `research` alongside `creative` so prompt generation stays
    grounded in the exact locked product attributes (color, pattern, gender,
    fit, visual_description) instead of guessing from scene palettes or the
    source URL slug.

    Themes are generated one call each, keyed by their index into
    creative.visual_themes - so a retry only re-calls the themes that
    actually failed, not the ones that already came back valid.
    """

    creative: CreativeDirection
    research: ProductResearch | None

    theme_sets: dict[int, ThemePromptSet]  # valid, validated results so far
    theme_models: dict[int, str]  # which model (primary/fallback) produced each - for observability
    theme_errors: dict[int, str]  # PROVIDER failures from the last generate pass (both models failed)
    theme_feedback: dict[int, str]  # VALIDATION failures from the last validate pass - the only
    # thing fed back into the next prompt, since a provider failure has nothing useful to feed back

    prompts: PromptGenerationOutput | None  # assembled only once every theme is valid
    model_used: str | None  # unique models used across themes, comma-joined

    retries: int
    error: str | None