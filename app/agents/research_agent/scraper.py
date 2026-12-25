"""
Scraping layer for the Product Research Agent.

Design goal: pull out as much *deterministic* signal as possible before the
LLM ever sees the page. Most ecommerce platforms (Shopify, WooCommerce,
Magento, custom storefronts using schema.org markup) embed a JSON-LD
`Product` block with name/price/brand/rating - if it's there, we get those
fields with zero hallucination risk and the LLM's job shrinks to the
qualitative fields (positioning, review synthesis) plus gap-filling.

Playwright (async) is used instead of requests/BeautifulSoup alone because
most modern product pages render key content (price, reviews) via JS.
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from PIL import Image, UnidentifiedImageError
from playwright.async_api import async_playwright

from app.core.config import settings
from app.agents.image_generation.utils import slugify_url
from app.agents.research_agent.schema import ScrapedProductData

logger = logging.getLogger(__name__)

# Common selectors where review text tends to live. Best-effort, not exhaustive -
# sites without matching selectors just fall back to whatever's in visible_text.
REVIEW_SELECTORS = [
    "[class*='review']",
    "[id*='review']",
    "[data-testid*='review']",
]


def _extract_json_ld_product(soup: BeautifulSoup) -> dict | None:
    """Find a schema.org Product block among any JSON-LD script tags."""
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue

        candidates = data if isinstance(data, list) else [data]
        for item in candidates:
            if not isinstance(item, dict):
                continue
            item_type = item.get("@type", "")
            type_str = item_type if isinstance(item_type, str) else " ".join(item_type)
            if "Product" in type_str:
                return item
            # Some sites nest the Product inside an @graph array
            for node in item.get("@graph", []) if isinstance(item.get("@graph"), list) else []:
                if isinstance(node, dict) and "Product" in str(node.get("@type", "")):
                    return node
    return None


def _extract_og_image(soup: BeautifulSoup) -> str | None:
    tag = soup.find("meta", property="og:image")
    return tag.get("content") if tag else None


_SKIP_IMAGE_TOKENS = (
    "logo",
    "icon",
    "sprite",
    "badge",
    "flag",
    "payment",
    "avatar",
    "placeholder",
    "tracking",
    "pixel",
    "spinner",
    "loader",
    "1x1",
    "bat.bing.com",
    "google-analytics",
    "doubleclick",
    "facebook.com/tr",
    "/action/0",
    "membershippdpbanner",
)


def _upgrade_cdn_image_url(url: str) -> list[str]:
    """Return [full_res_candidate, original] when Cloudflare /cdn-cgi/image/ resizing is present."""
    match = re.match(r"^(https?://[^/]+)/cdn-cgi/image/[^/]+/(.+)$", url)
    if match:
        full_res = f"{match.group(1)}/{match.group(2)}"
        if full_res != url:
            return [full_res, url]
    return [url]


def _variant_match_score(img_url: str, variant_slug: str, sku_tokens: list[str], color_tokens: list[str]) -> tuple[int, int]:
    """Higher score = better match for the exact selected product variant.

    Returns (match_tier, is_not_tiny_thumb):
      3 = exact variant slug match (e.g. '1000013435909-black-black')
      2 = numeric SKU match + variant color token match (e.g. '1000013435909' + 'black')
      1 = numeric SKU match only
      0 = unrelated DOM image
    """
    lower = img_url.lower()
    is_not_tiny = 0 if re.search(r"[hw]=(?:[1-9]\d|1\d\d|2[0-4]\d)\b", lower) else 1

    if variant_slug and variant_slug in lower:
        return (3, is_not_tiny)
    has_sku = any(tok in lower for tok in sku_tokens)
    if has_sku and color_tokens:
        # Match hyphen/underscore/slash-delimited color token so 'black' matches '-Black-BLACK-'
        if any(re.search(rf"[-_/]{re.escape(c)}[-_/.]", lower) for c in color_tokens):
            return (2, is_not_tiny)
    if has_sku:
        return (1, is_not_tiny)
    return (0, is_not_tiny)


def _best_src_from_srcset(srcset: str) -> str | None:
    """Return the highest-resolution URL from an HTML srcset attribute."""
    best_url: str | None = None
    best_score = -1.0
    for entry in srcset.split(","):
        parts = entry.strip().split()
        if not parts:
            continue
        url = parts[0]
        score = 1.0
        if len(parts) > 1:
            descriptor = parts[1].lower()
            if descriptor.endswith("w"):
                try:
                    score = float(descriptor[:-1])
                except ValueError:
                    pass
            elif descriptor.endswith("x"):
                try:
                    score = float(descriptor[:-1]) * 1000.0
                except ValueError:
                    pass
        if score > best_score:
            best_score = score
            best_url = url
    return best_url


def _is_likely_product_image_url(url: str) -> bool:
    lower = url.lower()
    if lower.startswith("data:") or lower.endswith((".svg", ".gif")):
        return False
    path_only = urlparse(lower).path
    if path_only.endswith((".svg", ".gif")):
        return False
    return not any(tok in lower for tok in _SKIP_IMAGE_TOKENS)


def _extract_img_tag_candidates(soup: BeautifulSoup) -> list[str]:
    """Pull product-photo candidates from rendered <img> and <picture> tags."""
    gallery_containers = soup.select(
        "[class*='gallery'], [class*='product-image'], [class*='pdp'], "
        "[id*='gallery'], [data-testid*='image'], main"
    )
    ordered_tags = []
    seen_ids: set[int] = set()
    for container in gallery_containers:
        for tag in container.find_all(["img", "source"]):
            if id(tag) not in seen_ids:
                seen_ids.add(id(tag))
                ordered_tags.append(tag)
    for tag in soup.find_all(["img", "source"]):
        if id(tag) not in seen_ids:
            seen_ids.add(id(tag))
            ordered_tags.append(tag)

    candidates: list[str] = []
    for tag in ordered_tags:
        # Skip explicitly tiny icons/thumbnails when dimensions are declared.
        for dim_attr in ("width", "height"):
            raw_dim = tag.get(dim_attr)
            if raw_dim is not None:
                try:
                    if int(re.sub(r"[^\d]", "", str(raw_dim)) or "0") in range(1, 150):
                        raw_dim = "SKIP"
                except ValueError:
                    pass
                if raw_dim == "SKIP":
                    break
        else:
            src: str | None = None
            srcset = tag.get("srcset") or tag.get("data-srcset")
            if srcset:
                src = _best_src_from_srcset(str(srcset))
            if not src:
                for attr in ("src", "data-src", "data-original", "data-lazy-src", "data-zoom-image"):
                    val = tag.get(attr)
                    if val and str(val).strip():
                        src = str(val).strip()
                        break
            if src:
                candidates.append(src)
    return candidates


def _extract_product_image_urls(
    soup: BeautifulSoup, json_ld_product: dict | None, base_url: str
) -> list[str]:
    """Collect deduplicated product image URLs from JSON-LD, meta tags, and rendered <img>/<picture>."""
    structured_urls: list[str] = []

    if isinstance(json_ld_product, dict):
        ld_img = json_ld_product.get("image")
        if isinstance(ld_img, str):
            structured_urls.append(ld_img)
        elif isinstance(ld_img, list):
            for item in ld_img:
                if isinstance(item, str):
                    structured_urls.append(item)
                elif isinstance(item, dict) and isinstance(item.get("url"), str):
                    structured_urls.append(item["url"])
        elif isinstance(ld_img, dict) and isinstance(ld_img.get("url"), str):
            structured_urls.append(ld_img["url"])

    for attr, val in (("property", "og:image"), ("name", "twitter:image")):
        tag = soup.find("meta", attrs={attr: val})
        if tag and tag.get("content"):
            structured_urls.append(str(tag["content"]))

    dom_urls = _extract_img_tag_candidates(soup)

    # Extract the exact variant slug (e.g. '1000013435909-black-black'),
    # numeric product IDs (6+ digits), and trailing color tokens so we pick
    # the SELECTED color variant rather than the first swatch (e.g. olive green).
    path_segments = [p for p in urlparse(base_url).path.split("/") if p]
    last_segment = path_segments[-1].lower() if path_segments else ""
    sku_tokens = [tok for tok in re.findall(r"\d{6,}", last_segment)]
    color_tokens = [
        tok for tok in re.findall(r"[a-z]{3,}", last_segment)
        if tok not in ("product", "item", "shop", "for", "men", "women")
    ]
    variant_slug = last_segment if sku_tokens and color_tokens else ""

    def _dedupe(urls: list[str], seen: set[str]) -> list[str]:
        out: list[str] = []
        for candidate in urls:
            candidate = candidate.strip()
            if not candidate or not _is_likely_product_image_url(candidate):
                continue
            absolute = urljoin(base_url, candidate)
            if absolute not in seen:
                seen.add(absolute)
                out.append(absolute)
        return out

    seen: set[str] = set()
    primary = _dedupe(structured_urls, seen)
    secondary = _dedupe(dom_urls, seen)

    if sku_tokens:
        # Stable sort preserves DOM order within the same match tier.
        secondary.sort(
            key=lambda u: _variant_match_score(u, variant_slug, sku_tokens, color_tokens),
            reverse=True,
        )

    return primary + secondary


def download_reference_image(image_urls: list[str], source_url: str) -> str | None:
    """Download the first valid product photo for visual grounding and critic comparison.

    Best-effort: returns None on any network/decode failure so scraping never
    fails just because a CDN blocks hotlinking.
    """
    if not image_urls:
        return None

    out_dir = Path(settings.reference_image_dir) / slugify_url(source_url)
    timeout_s = max(5.0, settings.scrape_timeout_ms / 1000)

    for raw_img_url in image_urls[:5]:
        for img_url in _upgrade_cdn_image_url(raw_img_url):
            try:
                resp = requests.get(
                    img_url,
                    timeout=timeout_s,
                    headers={
                        "User-Agent": settings.scrape_user_agent,
                        "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*;q=0.8",
                        "Referer": source_url,
                    },
                )
                resp.raise_for_status()
                data = getattr(resp, "content", None)
                if not data:
                    continue
                with Image.open(io.BytesIO(data)) as im:
                    fmt = (im.format or "PNG").upper()
                    im.load()
                    if im.width < 100 or im.height < 100:
                        continue
                    ext = "jpg" if fmt == "JPEG" else fmt.lower()
                    if ext not in ("jpg", "png", "webp"):
                        out_path = out_dir / "ref.png"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        im.convert("RGB").save(out_path, format="PNG")
                    else:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        out_path = out_dir / f"ref.{ext}"
                        out_path.write_bytes(data)
                return str(out_path)
            except (requests.RequestException, UnidentifiedImageError, OSError) as exc:
                logger.info("Reference image download failed for %s: %s", img_url, exc)
                continue

    return None


def _extract_visible_text(soup: BeautifulSoup, max_chars: int) -> str:
    """Strip script/style/nav/footer noise and return trimmed body text."""
    for element in soup(["script", "style", "nav", "footer", "svg", "noscript"]):
        element.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    return text[:max_chars]


def _extract_review_text(soup: BeautifulSoup, max_chars: int) -> str:
    """Best-effort collection of text from review-ish sections of the page."""
    chunks: list[str] = []
    seen_ids = set()

    for selector in REVIEW_SELECTORS:
        for element in soup.select(selector):
            if id(element) in seen_ids:
                continue
            seen_ids.add(id(element))
            text = element.get_text(separator=" ", strip=True)
            if len(text) > 20:  # skip near-empty matches like "Reviews (4)" labels
                chunks.append(text)

    combined = re.sub(r"\s+", " ", " ".join(chunks))
    return combined[:max_chars]


async def _goto_with_retries(page, url: str) -> None:
    """
    Navigate with a couple of fallbacks. `net::ERR_HTTP2_PROTOCOL_ERROR` shows
    up on some sites (Myntra among them) when the server's bot-detection layer
    tears down the connection mid-handshake rather than serving a normal
    response - it's not a timeout, so retrying with the same strategy usually
    just reproduces it immediately. We vary wait_until strategy and back off
    briefly between attempts instead of retrying identically.

    Each attempt gets a short timeout (`nav_attempt_timeout_ms`), not the
    full `scrape_timeout_ms` - the whole point of trying multiple strategies
    is to fail fast and move to the next one, not have each attempt burn the
    entire budget before we even get to try a fallback. `scrape_timeout_ms`
    is enforced as a ceiling across the *whole* sequence instead: once
    elapsed time crosses it, we stop trying further strategies rather than
    starting one we don't have budget left to finish.
    """
    strategies = ["domcontentloaded", "commit"]
    last_error: Exception | None = None
    start = time.monotonic()

    for attempt, wait_until in enumerate(strategies):
        elapsed_ms = (time.monotonic() - start) * 1000
        remaining_ms = settings.scrape_timeout_ms - elapsed_ms
        if remaining_ms <= 0:
            break

        attempt_timeout_ms = min(settings.nav_attempt_timeout_ms, remaining_ms)
        try:
            await page.goto(url, timeout=attempt_timeout_ms, wait_until=wait_until)
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < len(strategies) - 1:
                await page.wait_for_timeout(800)

    raise last_error  # type: ignore[misc]


def _review_count_hint(json_ld_product: dict | None) -> int | None:
    """
    Peek at JSON-LD's aggregateRating for a review count, if present, so we
    can skip scroll escalation entirely when structured data already tells
    us there are zero reviews - no point paying for a scroll pass to find
    text that provably doesn't exist. Returns None if we can't tell either
    way (absent or malformed), in which case escalation stays worth trying.
    """
    if not json_ld_product:
        return None
    agg = json_ld_product.get("aggregateRating")
    if not isinstance(agg, dict):
        return None
    for key in ("reviewCount", "ratingCount"):
        try:
            if agg.get(key) is not None:
                return int(agg[key])
        except (TypeError, ValueError):
            continue
    return None


async def _scroll_to_trigger_lazy_content(page) -> None:
    """
    Many third-party review widgets (Judge.me, Loox, Yotpo - common on
    Shopify stores) don't render on page load at all; they lazy-load via a
    scroll-based IntersectionObserver, only injecting content once their
    container scrolls into view. A headless browser that loads the page and
    sits still will never trigger this - there's no fixed wait that fixes it,
    because the trigger is scroll position, not time. Simulate a real visit
    by scrolling through the page in a few steps.
    """
    try:
        height = await page.evaluate("document.body.scrollHeight")
        steps = 6
        for i in range(1, steps + 1):
            await page.evaluate(f"window.scrollTo(0, {height} * {i} / {steps})")
            await page.wait_for_timeout(400)
        await page.evaluate("window.scrollTo(0, 0)")  # back to top, tidy but not required
    except Exception:
        pass


_CHALLENGE_MARKERS = (
    "verify your browser",
    "confirm you're human",
    "confirm you\u2019re human",
    "verify you are human",
    "just a moment",
    "checking your browser",
    "attention required",
    "access denied",
    "enable javascript and cookies",
    "captcha",
)


def _shopify_json_url(url: str) -> str | None:
    """The public product JSON endpoint for a Shopify product URL, if any.

    Shopify stores expose `/products/<handle>.json` without the storefront's
    bot challenge. It is the same product data the page renders from, so it
    is a safe fallback when the rendered page is only a challenge screen.
    """
    parsed = urlparse(url)
    match = re.search(r"/products/([^/?#]+)", parsed.path)
    if not match:
        return None
    handle = match.group(1)
    if handle.endswith(".json"):
        handle = handle[:-5]
    return f"{parsed.scheme}://{parsed.netloc}/products/{handle}.json"


def _looks_blocked(raw_title: str | None, visible_text: str) -> bool:
    """True when the page is a bot challenge or too sparse to extract from."""
    haystack = f"{raw_title or ''} {visible_text}".lower()
    if any(marker in haystack for marker in _CHALLENGE_MARKERS):
        return True
    # A real product page with almost no text is either a JS shell or a
    # challenge. The Shopify endpoint is cheap to try and fails safely.
    return len(visible_text.strip()) < 200


def _shopify_json_to_scraped(url: str, product: dict) -> ScrapedProductData:
    title = str(product.get("title") or "").strip()
    body_html = product.get("body_html") or ""
    description = BeautifulSoup(body_html, "html.parser").get_text(" ", strip=True)
    description = re.sub(r"\s+", " ", description).strip()
    vendor = product.get("vendor")
    product_type = product.get("product_type")
    tags = product.get("tags")
    variants = [v for v in (product.get("variants") or []) if isinstance(v, dict)]
    options = [o for o in (product.get("options") or []) if isinstance(o, dict)]
    images = [i for i in (product.get("images") or []) if isinstance(i, dict)]

    image_urls = [img.get("src") for img in images if img.get("src")]
    prices: list[float] = []
    for variant in variants:
        try:
            prices.append(float(variant.get("price")))
        except (TypeError, ValueError):
            continue
    currency = next(
        (v.get("price_currency") for v in variants if v.get("price_currency")), None
    )
    sku = next((v.get("sku") for v in variants if v.get("sku")), None)

    json_ld: dict = {
        "@type": "Product",
        "name": title,
        "description": description,
        "brand": {"@type": "Brand", "name": vendor} if vendor else None,
        "category": product_type,
        "image": image_urls,
        "sku": sku,
    }
    if prices:
        json_ld["offers"] = {
            "@type": "AggregateOffer",
            "priceCurrency": currency,
            "lowPrice": f"{min(prices):.2f}",
            "highPrice": f"{max(prices):.2f}",
            "offerCount": len(prices),
        }

    lines = [
        f"TITLE: {title}",
        f"VENDOR/BRAND: {vendor or ''}",
        f"PRODUCT TYPE: {product_type or ''}",
        f"TAGS: {tags or ''}",
        f"DESCRIPTION: {description}",
    ]
    if options:
        option_lines = [
            f"{option.get('name')}: {', '.join(map(str, option.get('values') or []))}"
            for option in options
        ]
        lines.append("OPTIONS: " + "; ".join(option_lines))
    if variants:
        lines.append("VARIANTS:")
        for variant in variants[:20]:
            lines.append(
                f"  - {variant.get('title')}: {variant.get('price')} "
                f"{variant.get('price_currency') or ''} "
                f"(SKU {variant.get('sku') or 'n/a'})"
            )

    return ScrapedProductData(
        url=url,
        raw_title=title or None,
        og_image=image_urls[0] if image_urls else None,
        image_urls=image_urls,
        json_ld_product=json_ld,
        visible_text="\n".join(lines)[: settings.max_visible_text_chars],
        review_text="",
        review_extraction_method="none",
    )


def _fetch_shopify_product(url: str) -> ScrapedProductData | None:
    """Fetch the Shopify product JSON fallback, or None if this isn't one."""
    json_url = _shopify_json_url(url)
    if json_url is None:
        return None
    try:
        response = requests.get(
            json_url,
            timeout=settings.scrape_timeout_ms / 1000,
            headers={
                "User-Agent": settings.scrape_user_agent,
                "Accept": "application/json",
            },
        )
        response.raise_for_status()
        product = response.json().get("product")
    except Exception as exc:  # noqa: BLE001 - a fallback must fail quietly
        logger.info("Shopify JSON fallback failed for %s: %s", json_url, exc)
        return None
    if not isinstance(product, dict):
        return None
    return _shopify_json_to_scraped(url, product)


async def scrape_product_page(url: str) -> ScrapedProductData:
    """
    Render `url` with Playwright and return everything the extraction node
    needs: JSON-LD product data (if any), OG image, cleaned visible text,
    and any review-section text found via heuristic selectors.

    Review extraction is a cost-aware escalation ladder, not a fixed
    strategy: check what's already there for free before paying for a
    scroll pass. There's no single strategy that reliably works across every
    site (static HTML, scroll-triggered widgets, click-to-reveal tabs, and
    iframe-embedded review apps all need different handling), and trying
    every strategy on every page would multiply latency across an entire
    bulk CSV run for no benefit on the majority of pages that don't need it.
    """
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True,
            # --disable-http2 works around ERR_HTTP2_PROTOCOL_ERROR seen on
            # some sites' bot-detection layers; --disable-blink-features
            # removes the most obvious automation fingerprint
            # (navigator.webdriver) that basic bot checks key off.
            args=["--disable-http2", "--disable-blink-features=AutomationControlled"],
        )
        context = await browser.new_context(
            user_agent=settings.scrape_user_agent,
            locale="en-US",
            timezone_id="Asia/Kolkata",
            viewport={"width": 1366, "height": 900},
            extra_http_headers={
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        page = await context.new_page()

        try:
            await _goto_with_retries(page, url)
        except Exception as exc:
            await context.close()
            await browser.close()
            fallback = _fetch_shopify_product(url)
            if fallback is not None:
                return fallback
            raise RuntimeError(
                f"Navigation failed after retries: {exc}. If this is a "
                f"'net::ERR_HTTP2_PROTOCOL_ERROR' or similar connection-level "
                f"error, the site's bot detection is likely rejecting the "
                f"request rather than the page failing to load - see README "
                f"'Known gaps' for options."
            ) from exc

        # Stage 1 (free): whatever's already in the DOM right after navigation,
        # no scrolling, no extra waiting beyond the goto itself.
        html = await page.content()
        soup = BeautifulSoup(html, "html.parser")
        json_ld_product = _extract_json_ld_product(soup)
        review_text = _extract_review_text(soup, settings.max_review_text_chars)
        review_extraction_method = "static"

        # Only escalate to scrolling if there's an actual signal it's worth
        # it: either we don't know the review count yet (structured data
        # absent, can't rule it out) or JSON-LD says reviews exist but we
        # didn't capture their text. If JSON-LD says reviewCount is 0, don't
        # bother scrolling - there's nothing to find.
        review_count_hint = _review_count_hint(json_ld_product)
        worth_escalating = len(review_text) < settings.min_review_text_chars and (
            review_count_hint is None or review_count_hint > 0
        )

        if worth_escalating:
            # Stage 2 (costs ~3-5s): scroll to trigger scroll-based lazy
            # loading (Judge.me/Loox/Yotpo-style widgets), then re-check.
            await _scroll_to_trigger_lazy_content(page)
            try:
                await page.wait_for_selector(
                    ", ".join(REVIEW_SELECTORS),
                    timeout=settings.review_wait_timeout_ms,
                )
            except Exception:
                pass

            html = await page.content()
            soup = BeautifulSoup(html, "html.parser")
            review_text = _extract_review_text(soup, settings.max_review_text_chars)
            review_extraction_method = "scroll" if len(review_text) >= settings.min_review_text_chars else "none"

        raw_title = await page.title()

        await context.close()
        await browser.close()

    image_urls = _extract_product_image_urls(soup, json_ld_product, url)
    scraped = ScrapedProductData(
        url=url,
        raw_title=raw_title,
        og_image=_extract_og_image(soup) or (image_urls[0] if image_urls else None),
        image_urls=image_urls,
        json_ld_product=json_ld_product,
        visible_text=_extract_visible_text(soup, settings.max_visible_text_chars),
        review_text=review_text,
        review_extraction_method=review_extraction_method,
    )

    if _looks_blocked(raw_title, scraped.visible_text):
        fallback = _fetch_shopify_product(url)
        if fallback is not None:
            logger.info("Using Shopify JSON fallback for %s", url)
            if fallback.image_urls and not fallback.reference_image_path:
                fallback.reference_image_path = download_reference_image(fallback.image_urls, url)
            return fallback

    if scraped.image_urls:
        scraped.reference_image_path = download_reference_image(scraped.image_urls, url)

    return scraped