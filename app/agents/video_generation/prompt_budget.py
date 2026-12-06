"""
Fit CogVideoX prompts into the T5-XXL text encoder's 226-token window.

The ComfyUI CogVideoX wrapper hard-codes `max_tokens = 226` in
`CogVideoTextEncode`. It does not truncate for us: a longer prompt is split
into multiple 226-token chunks, padded, concatenated, and then rejected with

    Prompt is too long, max tokens supported is 226 or less, got 452

(452 = two padded chunks of 226). Every video attempt for that theme then
fails before the sampler runs.

A character count is not a safe proxy for this limit. The prompts that
triggered the failure are 1204 and 1076 characters, which are 286 and 273
T5 tokens - well over the cap even though both are under the old 1200-char
check. Token counts here come from the same T5 tokenizer ComfyUI uses
(`comfy/text_encoders/t5_tokenizer/tokenizer.json`). When that file cannot
be found the fallback is deliberately conservative, because a prompt that is
too long costs an entire GPU attempt.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)

_TOKENIZER_RELATIVE = Path("comfy") / "text_encoders" / "t5_tokenizer" / "tokenizer.json"

# ComfyUI installs the tokenizer inside its own package, so there is no
# portable default. Check the layouts used by the common Windows installers;
# `comfyui_video_t5_tokenizer_path` overrides this for anything else.
_CANDIDATE_ROOTS = (
    Path("C:/ComfyUI/ComfyUI-Easy-Install/ComfyUI"),
    Path("C:/ComfyUI/ComfyUI"),
    Path("C:/ComfyUI"),
    Path("C:/ComfyUI_windows_portable/ComfyUI"),
    Path.home() / "ComfyUI",
    Path.home() / "ComfyUI-Easy-Install" / "ComfyUI",
    Path.home() / "ComfyUI_windows_portable" / "ComfyUI",
)


def _tokenizer_file(path: str | Path | None) -> Path | None:
    if not path:
        return None
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        candidate = candidate / "tokenizer.json"
    return candidate if candidate.is_file() else None


def _find_tokenizer_file() -> Path | None:
    configured = _tokenizer_file(settings.comfyui_video_t5_tokenizer_path)
    if configured is not None:
        return configured
    for root in _CANDIDATE_ROOTS:
        found = _tokenizer_file(root / _TOKENIZER_RELATIVE)
        if found is not None:
            return found
    return None


@lru_cache(maxsize=1)
def _tokenizer():
    """The T5 tokenizer ComfyUI uses, or None when it is not available."""
    path = _find_tokenizer_file()
    if path is None:
        logger.warning(
            "T5 tokenizer not found; falling back to a %s-character video "
            "prompt budget. Set COMFYUI_VIDEO_T5_TOKENIZER_PATH to ComfyUI's "
            "comfy/text_encoders/t5_tokenizer directory for an exact 226-token "
            "limit.",
            settings.comfyui_video_max_prompt_chars_fallback,
        )
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        logger.warning(
            "The 'tokenizers' package is not installed; using a conservative "
            "character budget for video prompts."
        )
        return None
    try:
        return Tokenizer.from_file(str(path))
    except Exception as exc:  # noqa: BLE001 - a bad tokenizer must not kill the stage
        logger.warning("Could not load T5 tokenizer from %s: %s", path, exc)
        return None


def _token_count(tokenizer, text: str) -> int:
    """Mirror ComfyUI's T5 tokenization of a prompt.

    `SDTokenizer.tokenize_with_weights` tokenizes each whitespace-separated
    word on its own, strips that word's end token, then appends one end token
    to the batch. Counting a whole string in one `encode` call is usually the
    same, but this is the exact path the wrapper enforces, so use it for the
    limit check.
    """
    ids: list[int] = []
    for word in (text or "").split():
        ids.extend(tokenizer.encode(word).ids[:-1])
    ids.append(1)  # T5 EOS
    return len(ids)


def count_tokens(text: str) -> int | None:
    """Number of T5 tokens including the end token, or None without a tokenizer."""
    tokenizer = _tokenizer()
    if tokenizer is None:
        return None
    return _token_count(tokenizer, text)


def _truncate_words(text: str, limit: int) -> str:
    """Trim to <= limit chars on a word boundary, without trailing punctuation."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return cut or text[:limit].rstrip(" ,;:-")


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Largest word prefix of `text` that fits in `max_tokens` T5 tokens."""
    text = " ".join((text or "").split())
    if max_tokens <= 0:
        return ""
    tokenizer = _tokenizer()
    if tokenizer is None:
        # Scale the configured character budget with the requested token
        # budget so a smaller max_tokens is still respected.
        configured_tokens = max(1, settings.comfyui_video_max_prompt_tokens)
        char_limit = (
            settings.comfyui_video_max_prompt_chars_fallback
            * max_tokens
            // configured_tokens
        )
        return _truncate_words(text, char_limit)
    if _token_count(tokenizer, text) <= max_tokens:
        return text

    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = " ".join(words[:mid]).rstrip(" ,;:-")
        if _token_count(tokenizer, candidate) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo]).rstrip(" ,;:-")


def fit_video_prompt(
    base_prompt: str,
    motion_description: str,
    max_tokens: int | None = None,
) -> tuple[str, bool]:
    """Return a combined prompt that fits CogVideoX's text encoder.

    The scene description is the verbose part, so keep the motion
    instruction (it is what makes the shot move) and trim the scene to fit.
    Returns `(prompt, was_clipped)`.
    """
    budget = (
        settings.comfyui_video_max_prompt_tokens if max_tokens is None else max_tokens
    )
    base = " ".join((base_prompt or "").split())
    motion = " ".join((motion_description or "").split())
    combined = f"{base} {motion}".strip()

    tokenizer = _tokenizer()
    if tokenizer is None:
        char_budget = settings.comfyui_video_max_prompt_chars_fallback
        if len(combined) <= char_budget:
            return combined, False
        motion = _truncate_words(motion, max(0, char_budget // 3))
        base = _truncate_words(base, max(0, char_budget - len(motion) - 1))
        return f"{base} {motion}".strip(), True

    if _token_count(tokenizer, combined) <= budget:
        return combined, False

    # Reserve at most two fifths of the window for motion. The prompts seen
    # in practice spend ~25-35% there, so the full motion instruction usually
    # survives; a runaway one is cut rather than crowding out the scene.
    motion_budget = max(0, min(budget, max(32, budget * 2 // 5)))
    motion = _truncate_to_tokens(motion, motion_budget)
    if not base:
        return _truncate_to_tokens(motion, budget), True

    words = base.split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = f"{' '.join(words[:mid]).rstrip(' ,;:-')} {motion}".strip()
        if _token_count(tokenizer, candidate) <= budget:
            lo = mid
        else:
            hi = mid - 1
    fitted = f"{' '.join(words[:lo]).rstrip(' ,;:-')} {motion}".strip()
    return fitted, True


def fit_negative_prompt(text: str, max_tokens: int | None = None) -> str:
    """Negative prompts go through the same encoder and need the same cap."""
    budget = (
        settings.comfyui_video_max_prompt_tokens if max_tokens is None else max_tokens
    )
    return _truncate_to_tokens(text, budget)
