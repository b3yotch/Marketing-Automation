"""Tests for user-configurable theme and image counts (e.g. 2 themes, 5 images -> [3, 2])."""

from __future__ import annotations

import builtins

import pytest

from app.agents.creative_strategy_agent import nodes as creative_nodes
from app.agents.creative_strategy_agent.prompts import build_user_prompt as build_creative_prompt
from app.agents.creative_strategy_agent.schema import CreativeDirection, VisualTheme
from app.agents.image_generation import nodes as img_nodes
from app.agents.image_generation.utils import distribute_total
from app.agents.prompt_gen_agent.schema import (
    ImageGenerationPrompt,
    PromptGenerationOutput,
    ThemePromptSet,
    VideoGenerationPrompt,
)
from app.agents.research_agent.schema import ProductResearch
from scripts import run_batch


def _theme(name: str) -> VisualTheme:
    return VisualTheme(
        setting=name, mood="clean", color_palette="neutral", focal_elements=["garment"]
    )


def _prompt_set(setting: str) -> ThemePromptSet:
    return ThemePromptSet(
        source_setting=setting,
        image_prompt=ImageGenerationPrompt(positive_prompt="x", aspect_ratio="4:5"),
        video_prompt=VideoGenerationPrompt(base_prompt="x", motion_description="pan"),
    )


def test_distribute_total_splits_evenly():
    assert distribute_total(5, 2) == [3, 2]
    assert distribute_total(5, 3) == [2, 2, 1]
    assert distribute_total(6, 2) == [3, 3]
    assert distribute_total(7, 3) == [3, 2, 2]


def test_creative_prompt_and_validation_enforce_num_themes():
    research = ProductResearch(source_url="https://example.com/p/1", title="Black Shorts")
    text = build_creative_prompt(research, num_themes=2)
    assert "EXACTLY 2 visual_themes" in text

    too_few = CreativeDirection(
        source_url=research.source_url,
        hooks=["h"],
        captions=["c"],
        visual_themes=[_theme("only one")],
    )
    out = creative_nodes.validate_node({"creative": too_few, "num_themes": 2, "retries": 0})
    assert "expected 2, got 1" in out["error"]

    exact = CreativeDirection(
        source_url=research.source_url,
        hooks=["h"],
        captions=["c"],
        visual_themes=[_theme("one"), _theme("two")],
    )
    ok = creative_nodes.validate_node({"creative": exact, "num_themes": 2, "retries": 0})
    assert ok["error"] is None


async def test_creative_generate_node_trims_extra_themes(monkeypatch):
    research = ProductResearch(source_url="https://example.com/p/1", title="Black Shorts")
    three_themes = CreativeDirection(
        source_url=research.source_url,
        hooks=["h"],
        captions=["c"],
        visual_themes=[_theme("one"), _theme("two"), _theme("three")],
    )

    async def fake_groq(**kwargs):
        return three_themes.model_copy(deep=True)

    monkeypatch.setattr(creative_nodes, "structured_chat_groq", fake_groq)
    out = await creative_nodes.generate_node(
        {"research": research, "market_context": "", "num_themes": 2, "retries": 0}
    )
    assert len(out["creative"].visual_themes) == 2
    assert [t.setting for t in out["creative"].visual_themes] == ["one", "two"]


def test_image_start_node_uses_total_images_override(monkeypatch):
    monkeypatch.setattr(img_nodes._client, "check_checkpoint", lambda ckpt: None)
    prompts = PromptGenerationOutput(
        source_url="https://example.com/p/1",
        prompt_sets=[_prompt_set("theme 1"), _prompt_set("theme 2")],
    )
    out = img_nodes.start_node({"prompts": prompts, "total_images": 5})
    assert out["theme_image_counts"] == [3, 2]


def test_resolve_themes_and_images_interactive(monkeypatch):
    answers = iter(["2", "5"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    themes, images = run_batch._resolve_themes_and_images(
        None, None, "selection", interactive=True
    )
    assert (themes, images) == (2, 5)
    assert distribute_total(images, themes) == [3, 2]


def test_resolve_themes_and_images_rejects_fewer_images_than_themes():
    with pytest.raises(ValueError, match="must be >= --themes"):
        run_batch._resolve_themes_and_images(3, 2, "selection", interactive=False)
