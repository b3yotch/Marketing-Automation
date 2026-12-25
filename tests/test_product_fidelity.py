"""Regression tests for product-fidelity fixes across Agents 1, 2, 3, 4, and 5."""

from __future__ import annotations

from bs4 import BeautifulSoup
from PIL import Image

from app.agents.creative_strategy_agent.prompts import build_user_prompt as build_creative_prompt
from app.agents.creative_strategy_agent.schema import CreativeDirection, VisualTheme
from app.agents.image_generation.nodes import _compose_positive_prompt, _sanitize_negative_prompt
from app.agents.image_generation.schema import GeneratedImage, ImageGenerationOutput, ThemeGenerationResult
from app.agents.image_selection_agent import nodes as sel_nodes
from app.agents.image_selection_agent.prompts import build_user_prompt as build_critic_prompt
from app.agents.image_selection_agent.schema import ImageCandidateScore, ImageCritiqueResponse
from app.agents.prompt_gen_agent.nodes import _clean_negative_prompt
from app.agents.prompt_gen_agent.prompts import build_user_prompt as build_prompt_gen_prompt
from app.agents.research_agent.schema import ProductResearch
from app.agents.research_agent.scraper import _extract_product_image_urls


def _sample_research() -> ProductResearch:
    return ProductResearch(
        source_url="https://www.maxfashion.in/in/en/SHOP-Max-Beige-Men-Solid-Athleisure-Shorts-For-Men/p/1000013435909-Black-BLACK",
        title="Men Solid Athleisure Shorts",
        brand="Max Fashion",
        price="404",
        currency="INR",
        color="Black",
        pattern="Solid",
        gender="Men",
        fit="Knee-Length",
        visual_description="Solid matte black knee-length shorts with elastic drawstring waist and no logo or print.",
        features=["Solid design", "Elasticated waistband"],
        specifications={"gender": "Men", "design": "Solid", "length": "Knee-Length"},
    )


def _sample_creative(research: ProductResearch) -> CreativeDirection:
    return CreativeDirection(
        source_url=research.source_url,
        hooks=["Stay snug, stay moving."],
        captions=["Solid style, elastic comfort."],
        visual_themes=[
            VisualTheme(
                setting="Gym locker room with lockers and a towel rack",
                mood="Energetic",
                color_palette="Crisp white, charcoal, teal accents",
                focal_elements=["Knee-length shorts"],
            )
        ],
    )


def test_old_research_checkpoint_shape_remains_valid():
    legacy = ProductResearch(source_url="https://example.com/p/1", title="Legacy Tee")
    assert legacy.color is None
    assert legacy.image_urls == []
    assert legacy.reference_image_path is None
    assert legacy.visual_description == ""


def test_extract_product_image_urls_dedupes_and_resolves_relative():
    html = """
    <html><head>
      <meta property="og:image" content="/images/main.jpg" />
      <meta name="twitter:image" content="https://cdn.example.com/alt.jpg" />
    </head></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    ld = {"image": ["https://cdn.example.com/alt.jpg", {"url": "/images/side.jpg"}]}
    urls = _extract_product_image_urls(soup, ld, "https://shop.example.com/p/1")
    assert urls == [
        "https://cdn.example.com/alt.jpg",
        "https://shop.example.com/images/side.jpg",
        "https://shop.example.com/images/main.jpg",
    ]


def test_creative_prompt_includes_locked_visual_fields():
    research = _sample_research()
    text = build_creative_prompt(research)
    assert "product_color (LOCKED): Black" in text
    assert "product_pattern (LOCKED): Solid" in text
    assert "gender: Men" in text
    assert "visual_description (from product photo):" in text


def test_prompt_gen_drops_misleading_url_slug_and_locks_product():
    research = _sample_research()
    creative = _sample_creative(research)
    prompt = build_prompt_gen_prompt(creative, 0, research=research)
    assert "SHOP-Max-Beige" not in prompt
    assert "Beige" not in prompt
    assert "Color (LOCKED): Black" in prompt
    assert "Pattern/Design (LOCKED): Solid" in prompt
    assert "Gender: Men" in prompt
    assert "background/lighting/props ONLY" in prompt


def test_extract_product_image_urls_falls_back_to_rendered_img_and_sku_priority():
    html = """
    <html><body>
      <img src="/static/brand-logo.png" width="200" height="80" />
      <img src="/icons/cart.svg" />
      <img src="https://cdn.example.com/tiny.jpg" width="60" height="60" />
      <div class="product-gallery">
        <img srcset="https://cdn.example.com/other_400.jpg 400w, https://cdn.example.com/other_1200.jpg 1200w" />
        <img data-src="https://cdn.example.com/1000013435909-black.jpg" />
      </div>
    </body></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    urls = _extract_product_image_urls(
        soup, None, "https://www.maxfashion.in/in/en/p/1000013435909-Black-BLACK"
    )
    assert urls == [
        "https://cdn.example.com/1000013435909-black.jpg",
        "https://cdn.example.com/other_1200.jpg",
    ]


def test_extract_product_image_urls_matches_exact_variant_slug_and_filters_beacons():
    from app.agents.research_agent.scraper import _upgrade_cdn_image_url

    html = """
    <html><body>
      <img src="https://media.landmarkshops.in/cdn-cgi/image/h=235,w=235,q=85,fit=cover/max-new/1100104465-Green-OLIVEGREEN-1000013435909_01-2100.jpg" />
      <img src="https://media.landmarkshops.in/cdn-cgi/image/h=235,w=235,q=85,fit=cover/max-new/1100104465-Black-BLACK-1000013435909_01-2100.jpg" />
      <img src="https://media.landmarkshops.in/cdn-cgi/image/h=235,w=235,q=85,fit=cover/max-new/1000013435909-Black-BLACK-1000013435909_01-2100.jpg" />
      <img src="https://bat.bing.com/action/0?ti=149010668" />
      <img src="https://assets-cloud.landmarkshops.in/website_images/static-pages/brand_exp/images/max/desktop-membershipPdpBanner.png" />
    </body></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    urls = _extract_product_image_urls(
        soup,
        None,
        "https://www.maxfashion.in/in/en/SHOP-Max-Beige-Men-Solid-Athleisure-Shorts-For-Men/p/1000013435909-Black-BLACK",
    )
    assert urls[0].endswith("/1000013435909-Black-BLACK-1000013435909_01-2100.jpg")
    assert all("bat.bing.com" not in u and "membershipPdpBanner" not in u for u in urls)
    assert _upgrade_cdn_image_url(urls[0]) == [
        "https://media.landmarkshops.in/max-new/1000013435909-Black-BLACK-1000013435909_01-2100.jpg",
        urls[0],
    ]


def test_prompt_gen_negative_prompt_strips_no_and_drops_patch_inducing_terms():
    research = _sample_research()
    cleaned = _clean_negative_prompt(
        "no text, no watermark, blur, Logo, graphic print, pattern, brand mark", research
    )
    parts = [p.strip().lower() for p in cleaned.split(",")]
    assert "text" in parts
    assert "watermark" in parts
    assert "no text" not in parts
    assert "graphic print" not in parts
    assert "pattern" not in parts
    assert "brand mark" not in parts
    assert parts.count("logo") == 1


async def test_tavily_disabled_by_default(monkeypatch):
    from app.agents.creative_strategy_agent import market_research
    from app.core.config import settings

    monkeypatch.setattr(settings, "tavily_api_key", "dummy-key")
    assert settings.enable_tavily_market_research is False
    assert settings.comfyui_cfg == 5.0
    assert await market_research.fetch_market_context(_sample_research()) == ""


def test_image_gen_composes_style_notes_and_sanitizes_negative_prompt():
    pos = _compose_positive_prompt("Black knee-length men's shorts on rooftop", "photorealistic, high detail")
    assert pos == "Black knee-length men's shorts on rooftop. photorealistic, high detail"
    assert _compose_positive_prompt("Macro shot of jeans", "macro shot") == "Macro shot of jeans"
    assert _sanitize_negative_prompt("no blur, no logo, watermark, Blur") == "blur, logo, watermark"


def test_critic_prompt_labels_reference_and_product_spec():
    research = _sample_research()
    text = build_critic_prompt(
        "Gym locker room",
        2,
        research=research,
        has_reference_image=True,
        positive_prompt="Men's solid black knee-length shorts in locker room.",
    )
    assert "Color: Black" in text
    assert "Image 1 is the OFFICIAL REFERENCE PRODUCT PHOTO" in text
    assert "Images 2 to 3 are the 2 CANDIDATE images" in text
    assert "best_index in 0..1" in text


async def test_select_node_prepends_reference_and_handles_extra_score(monkeypatch, tmp_path):
    ref_path = tmp_path / "ref.png"
    cand0 = tmp_path / "cand0.png"
    cand1 = tmp_path / "cand1.png"
    for p in (ref_path, cand0, cand1):
        Image.new("RGB", (64, 64), (10, 10, 10)).save(p)

    seen_paths: list[str] = []

    async def fake_vision(*, model, system_prompt, user_prompt, image_paths, schema, temperature, num_predict):
        seen_paths.extend(image_paths)
        # Simulate model mistakenly scoring the reference image at index 0 too.
        return ImageCritiqueResponse(
            candidate_scores=[
                ImageCandidateScore(score=100, issue=""),
                ImageCandidateScore(score=25, issue="Wrong color"),
                ImageCandidateScore(score=88, issue=""),
            ],
            best_index=2,
            rationale="Candidate 2 matches the black shorts.",
        )

    monkeypatch.setattr(sel_nodes, "structured_chat_vision", fake_vision)

    research = _sample_research()
    research.reference_image_path = str(ref_path)
    images = ImageGenerationOutput(
        source_url=research.source_url,
        theme_results=[
            ThemeGenerationResult(
                source_setting="Gym locker room",
                aspect_ratio="4:5",
                resolved_width=896,
                resolved_height=1152,
                generation_time_seconds=1.0,
                images=[
                    GeneratedImage(filename="c0.png", local_path=str(cand0), width=64, height=64, seed=1),
                    GeneratedImage(filename="c1.png", local_path=str(cand1), width=64, height=64, seed=2),
                ],
            )
        ],
    )

    out = await sel_nodes.select_node(
        {
            "images": images,
            "research": research,
            "current_theme_index": 0,
            "completed_theme_results": [],
            "retries": 0,
        }
    )

    assert seen_paths == [str(ref_path), str(cand0), str(cand1)]
    res = out["completed_theme_results"][0]
    assert res.selected_local_path == str(cand1)
    assert len(res.candidate_scores) == 2
    assert res.candidate_scores[1].score == 88
    assert res.status == "selected"
