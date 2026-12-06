from __future__ import annotations

import pytest

from app.agents.video_generation import prompt_budget
from app.agents.video_generation.prompt_budget import (
    count_tokens,
    fit_negative_prompt,
    fit_video_prompt,
)

requires_tokenizer = pytest.mark.skipif(
    prompt_budget._tokenizer() is None,
    reason="ComfyUI's T5 tokenizer is not available on this machine",
)

LONG_SCENE = (
    "The opening frame shows a stylish young adult seated at a modern rooftop "
    "cafe as twilight deepens. They are dressed in a black turtleneck sweater "
    "with a ribbed hem, tailored trousers, and minimal jewelry. The table holds "
    "a ceramic coffee cup, a folded newspaper, and a small vase of dried "
    "flowers. Warm string lights trace the railing behind them, while the city "
    "skyline fades into a soft blue haze. The camera holds a medium shot that "
    "keeps the sweater's texture and silhouette clearly readable. "
) * 2

MOTION = (
    "slow dolly-in toward the model while she brings the coffee cup closer to "
    "her lips, then a gentle five-degree pan to the right revealing more of the "
    "skyline, followed by a subtle clockwise rotation of the model on a swivel "
    "chair, keeping the sweater in focus; background city lights drift softly"
)


def test_short_prompt_is_left_alone():
    fitted, clipped = fit_video_prompt("A person on a roof.", "slow pan right.")

    assert fitted == "A person on a roof. slow pan right."
    assert clipped is False


@requires_tokenizer
def test_long_prompt_fits_226_tokens_and_keeps_the_motion():
    before = f"{LONG_SCENE} {MOTION}"
    assert count_tokens(before) > 226

    fitted, clipped = fit_video_prompt(LONG_SCENE, MOTION)

    assert clipped is True
    assert count_tokens(fitted) <= 226
    # The motion is what makes the shot move, so it survives the trim.
    assert MOTION in fitted
    assert fitted.startswith("The opening frame")


@requires_tokenizer
def test_comfy_style_tokenization_also_fits():
    # ComfyUI tokenizes each whitespace-separated word separately, strips
    # each word's end token, then appends one end token. That normally
    # matches whole-text tokenization, but the wrapper enforces this count.
    tokenizer = prompt_budget._tokenizer()
    fitted, _ = fit_video_prompt(LONG_SCENE, MOTION)

    ids: list[int] = []
    for word in fitted.split():
        ids.extend(tokenizer.encode(word).ids[:-1])
    ids.append(1)

    assert len(ids) <= 226


@requires_tokenizer
def test_overlong_motion_is_cut_before_the_scene_disappears():
    motion = "pan right, " * 200

    fitted, clipped = fit_video_prompt("A red sweater on a chair.", motion)

    assert clipped is True
    assert count_tokens(fitted) <= 226
    assert fitted.startswith("A red sweater on a chair.")
    assert "pan right" in fitted


@requires_tokenizer
def test_negative_prompt_is_capped():
    fitted = fit_negative_prompt("low quality, " * 200)

    assert count_tokens(fitted) <= 226


def test_character_fallback_never_exceeds_the_budget(monkeypatch):
    monkeypatch.setattr(prompt_budget, "_tokenizer", lambda: None)
    monkeypatch.setattr(
        prompt_budget.settings, "comfyui_video_max_prompt_chars_fallback", 200
    )

    fitted, clipped = fit_video_prompt("word " * 200, "pan right")

    assert clipped is True
    assert len(fitted) <= 200


@requires_tokenizer
def test_generate_node_sends_a_fitted_prompt_to_comfyui(monkeypatch, tmp_path):
    from app.agents.image_selection_agent.schema import (
        ImageSelectionOutput,
        ThemeSelectionResult,
    )
    from app.agents.prompt_gen_agent.schema import (
        ImageGenerationPrompt,
        PromptGenerationOutput,
        ThemePromptSet,
        VideoGenerationPrompt,
    )
    from app.agents.video_generation import nodes

    selected = tmp_path / "selected.png"
    selected.write_bytes(b"png")
    state = {
        "prompts": PromptGenerationOutput(
            source_url="https://shop/x",
            prompt_sets=[
                ThemePromptSet(
                    source_setting="rooftop",
                    image_prompt=ImageGenerationPrompt(
                        positive_prompt="p", aspect_ratio="1:1"
                    ),
                    video_prompt=VideoGenerationPrompt(
                        base_prompt=LONG_SCENE, motion_description=MOTION
                    ),
                )
            ],
        ),
        "selection": ImageSelectionOutput(
            source_url="https://shop/x",
            theme_results=[
                ThemeSelectionResult(
                    source_setting="rooftop", selected_local_path=str(selected)
                )
            ],
        ),
        "current_theme_index": 0,
        "retries": 0,
        "video_workflow_template": {},
        "run_id": "run1",
    }

    class DummyJob:
        active = False
        current_phase = "upload"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def set_probes(self, **kwargs):
            pass

        def phase(self, name):
            self.current_phase = name

        def submitted(self, prompt_id):
            pass

        def completed(self, entry):
            pass

        def outputs(self, names, count):
            pass

        def fail(self, *args, **kwargs):
            pass

        def set_meta(self, **kwargs):
            pass

    class FakeClient:
        last_cancel = None

        def __init__(self):
            self.workflow_kwargs = None

        def interrupt(self):
            pass

        def queue_snapshot(self):
            return {}

        def system_stats(self):
            return {}

        def get_history_entry(self, prompt_id):
            return {}

        def upload_image(self, path):
            return "uploaded.png"

        def build_video_workflow(self, template, **kwargs):
            self.workflow_kwargs = kwargs
            return {}

        def queue_prompt(self, workflow):
            return "prompt-id"

        def wait_for_completion(self, prompt_id):
            return {"outputs": {}}

        def extract_video_outputs(self, entry):
            return [{"filename": "v.mp4", "subfolder": ""}]

    client = FakeClient()
    monkeypatch.setattr(nodes, "_client", client)
    monkeypatch.setattr(
        nodes, "_save_video_locally", lambda **kwargs: ("outputs/v.mp4", "v.mp4")
    )
    monkeypatch.setattr(nodes.obs, "comfy_job", lambda **kwargs: DummyJob())

    out = nodes.generate_node(state)

    assert out["error"] is None
    prompt = client.workflow_kwargs["positive_prompt"]
    assert count_tokens(prompt) <= 226
    assert prompt == fit_video_prompt(LONG_SCENE, MOTION)[0]
