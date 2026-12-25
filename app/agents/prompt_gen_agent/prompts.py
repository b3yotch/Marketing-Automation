"""
System + user prompt construction for the Prompt Generation Agent.

Kept in its own module (not inlined in nodes.py) for the same reason as the
other agents: the prompt text is the thing most likely to get iterated on
after seeing real model output, and keeping it isolated makes that
iteration a one-file diff.

One call per visual_theme, not one call for all themes: asking a model to
return exactly N entries in one response let it silently merge or drop a
theme (see Prompt_generation.md). Per-theme calls make the count a property
of the code, not something the model has to get right.
"""

from __future__ import annotations

from app.agents.creative_strategy_agent.schema import CreativeDirection
from app.agents.research_agent.schema import ProductResearch

SYSTEM_PROMPT = """You are a prompt engineer for AI image and video generation \
models (Stable Diffusion XL image models, and an image-to-video model run via \
ComfyUI). You are given the LOCKED product specification and ONE visual theme \
from a product's creative direction, plus the hooks and captions already \
decided by a separate creative strategy step. Your job is ONLY to translate \
that theme into concrete, generation-ready prompts that depict the EXACT \
product accurately. You do not invent new creative direction, new hooks, new \
captions, or alternate product colors/patterns.

Produce:
- source_setting: the theme's setting, copied verbatim.
- An image prompt:
  - positive_prompt: concise (roughly 40-65 words so SDXL's CLIP encoder \
keeps high attention on the product), starting immediately with the exact \
subject gender, garment/product type, LOCKED color, pattern, and fit from the \
product specification (for solid items write "plain solid unprinted" fabric \
with a clean smooth surface), then the setting, lighting, composition, and \
style. Always show apparel worn naturally on a human model (never floating, \
draped awkwardly, sitting alone on a desk, or standing on top of furniture/benches). \
The theme's `color_palette` applies ONLY to the background, lighting, and \
props - NEVER apply scene palette colors, trims, stripes, or accents to the \
product itself. Do NOT include mirrors, neon signs, readable signs, street \
murals, or brand names inside positive_prompt. Avoid physically contradictory \
descriptions (e.g. "wearing the tee draped over his arm").
  - negative_prompt: short comma-separated unwanted elements ONLY — NEVER \
prefix items with "no " (write `watermark, text, logo, blur`, NOT `no text, no blur`). \
Keep it concise (e.g. `watermark, text, logo, blur, distortion`); do NOT stuff \
garment-print phrases like `graphic print, pattern, brand mark` into the \
negative prompt because SDXL can compensate by rendering blank square/box \
patches on plain shirts. Exclude opposite gender/garment types only when \
relevant (e.g. `women, skirt`).
  - aspect_ratio: fits the composition ('1:1', '4:5', '9:16', '16:9', etc.).
- A video prompt: the same accurate product and visual description, written \
densely and verbosely (this video model was trained on long, detailed \
captions - do not compress it), plus explicit camera/subject motion in \
concrete cinematography terms (e.g. "slow dolly-in", "static camera, product \
rotates on turntable", "handheld pan left to right") - never vague terms like \
"dynamic" or "exciting". This is an IMAGE-TO-VIDEO model: a specific \
already-generated image will be the starting frame, so describe what that \
starting frame already shows. Do not mention duration, frame rate, or \
resolution.
- A short list of hooks and captions, copied VERBATIM from the ones given, \
that pair well with this specific visual - never write new ones.

Do not describe any text, words, logos, or typography appearing inside the \
generated image or video - these models render legible text unreliably, and \
any text overlay is composited separately downstream."""


def _format_product_spec(research: ProductResearch | None) -> str:
    if research is None:
        return "PRODUCT SPECIFICATION: (not provided)\n\n"

    lines = ["PRODUCT SPECIFICATION (LOCKED - DO NOT ALTER COLOR, GENDER, PATTERN, OR FIT):"]
    lines.append(f"  Title: {research.title}")
    gender = research.gender or research.specifications.get("gender")
    if gender:
        lines.append(f"  Gender: {gender}")
    if research.color:
        lines.append(f"  Color (LOCKED): {research.color}")
    if research.pattern:
        lines.append(f"  Pattern/Design (LOCKED): {research.pattern}")
    if research.fit:
        lines.append(f"  Fit/Silhouette: {research.fit}")
    if research.visual_description:
        lines.append(f"  Visual description (from product photo): {research.visual_description}")
    if research.features:
        lines.append(f"  Features: {', '.join(research.features)}")
    if research.specifications:
        spec_str = ", ".join(f"{k}: {v}" for k, v in research.specifications.items() if k != "manufacturer")
        if spec_str:
            lines.append(f"  Specifications: {spec_str}")
    return "\n".join(lines) + "\n\n"


def build_user_prompt(
    creative: CreativeDirection,
    theme_index: int,
    *,
    research: ProductResearch | None = None,
    previous_error: str | None = None,
) -> str:
    """
    Build the user-turn prompt for ONE visual theme of a CreativeDirection.

    Deliberately does NOT include `creative.source_url` because ecommerce URL
    slugs frequently contain stale base colors (e.g. 'Beige' on a 'Black'
    variant SKU), which caused the prompt generator to hallucinate the wrong
    product color. Product grounding comes exclusively from `research`.
    """
    theme = creative.visual_themes[theme_index]
    total = len(creative.visual_themes)

    others = [t.setting for i, t in enumerate(creative.visual_themes) if i != theme_index]
    others_block = ""
    if others:
        others_block = (
            "Other themes for this product (handled in separate requests - do NOT "
            "describe them here; just prefer hooks and captions that suit THIS "
            "theme over ones that better suit these):\n"
            + "\n".join(f"- {s}" for s in others)
            + "\n\n"
        )

    hooks_block = "\n".join(f"- {h}" for h in creative.hooks) or "(none provided)"
    captions_block = "\n".join(f"- {c}" for c in creative.captions) or "(none provided)"
    focal = ", ".join(theme.focal_elements) or "(none specified)"

    prompt = f"""{_format_product_spec(research)}Visual theme to translate into generation prompts (theme {theme_index + 1} of {total}):
  Setting: {theme.setting}
  Mood: {theme.mood}
  Scene color palette (background/lighting/props ONLY — do NOT recolor the product): {theme.color_palette}
  Focal elements: {focal}

{others_block}Available hooks (select from these VERBATIM for suggested_hooks - do not invent new ones):
{hooks_block}

Available captions (select from these VERBATIM for suggested_captions - do not invent new ones):
{captions_block}

Messaging notes / caveats from the creative strategy step:
{creative.messaging_notes or '(none)'}
"""

    if previous_error:
        prompt += (
            f"\nYour previous attempt for this theme failed validation for this reason: "
            f"{previous_error}\nCorrect this in your new response."
        )

    return prompt