"""The Shopify JSON fallback in the Product Research scraper.

The rendered storefront started returning a bot challenge ("Verify your
browser", ~95 characters of visible text), which left the extraction model
with no title. Shopify exposes the same product record at
`/products/<handle>.json` without the challenge, so the scraper falls back
to it when the page looks blocked or too sparse.

These tests cover the URL builder, the blocked-page heuristic, the JSON to
`ScrapedProductData` conversion, and the fetch wrapper's failure paths.
"""

from __future__ import annotations

import pytest
import requests

from app.agents.research_agent import scraper
from app.agents.research_agent.schema import ScrapedProductData
from app.core.config import settings


def _product() -> dict:
    return {
        "title": "Black Turtleneck Sweater",
        "body_html": "<p>Soft &amp; warm.</p><ul><li>Ribbed</li></ul>",
        "vendor": "Banana Club",
        "product_type": "Sweater",
        "tags": ["black", "winter"],
        "options": [{"name": "Size", "values": ["S", "M"]}],
        "variants": [
            {
                "title": "S",
                "price": "1499.00",
                "price_currency": "INR",
                "sku": "SW-S",
            },
            {
                "title": "M",
                "price": "1599.00",
                "price_currency": "INR",
                "sku": "SW-M",
            },
        ],
        "images": [
            {"src": "https://cdn.example.com/1.jpg"},
            {"src": "https://cdn.example.com/2.jpg"},
        ],
    }


class _FakeResponse:
    def __init__(self, payload: dict | None = None, error: Exception | None = None):
        self._payload = payload
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def test_shopify_json_url_builds_the_product_endpoint():
    assert (
        scraper._shopify_json_url(
            "https://bananaclub.co.in/products/black-turtle-neck-sweater?variant=1"
        )
        == "https://bananaclub.co.in/products/black-turtle-neck-sweater.json"
    )
    assert (
        scraper._shopify_json_url(
            "https://bananaclub.co.in/products/black-turtle-neck-sweater/"
        )
        == "https://bananaclub.co.in/products/black-turtle-neck-sweater.json"
    )
    assert (
        scraper._shopify_json_url(
            "https://bananaclub.co.in/products/black-turtle-neck-sweater.json"
        )
        == "https://bananaclub.co.in/products/black-turtle-neck-sweater.json"
    )


def test_shopify_json_url_returns_none_for_non_product_urls():
    assert scraper._shopify_json_url("https://bananaclub.co.in/collections/all") is None
    assert scraper._shopify_json_url("https://bananaclub.co.in/") is None


def test_looks_blocked_detects_challenge_markers():
    assert scraper._looks_blocked(None, "Verify your browser to continue")
    assert scraper._looks_blocked("Just a moment...", "x" * 500)
    assert scraper._looks_blocked("", "please complete the CAPTCHA")


def test_looks_blocked_detects_a_sparse_page():
    assert scraper._looks_blocked("Black Sweater", "too little text")
    assert not scraper._looks_blocked("Black Sweater", "x" * 200)


def test_shopify_json_to_scraped_builds_json_ld_and_visible_text():
    scraped = scraper._shopify_json_to_scraped(
        "https://bananaclub.co.in/products/black-turtle-neck-sweater", _product()
    )

    assert isinstance(scraped, ScrapedProductData)
    assert scraped.raw_title == "Black Turtleneck Sweater"
    assert scraped.og_image == "https://cdn.example.com/1.jpg"
    assert scraped.review_text == ""
    assert scraped.review_extraction_method == "none"

    product = scraped.json_ld_product
    assert product is not None
    assert product["name"] == "Black Turtleneck Sweater"
    assert product["description"] == "Soft & warm. Ribbed"
    assert product["brand"] == {"@type": "Brand", "name": "Banana Club"}
    assert product["category"] == "Sweater"
    assert product["sku"] == "SW-S"
    assert product["image"] == [
        "https://cdn.example.com/1.jpg",
        "https://cdn.example.com/2.jpg",
    ]
    assert product["offers"] == {
        "@type": "AggregateOffer",
        "priceCurrency": "INR",
        "lowPrice": "1499.00",
        "highPrice": "1599.00",
        "offerCount": 2,
    }

    assert "TITLE: Black Turtleneck Sweater" in scraped.visible_text
    assert "VENDOR/BRAND: Banana Club" in scraped.visible_text
    assert "PRODUCT TYPE: Sweater" in scraped.visible_text
    assert "TAGS: ['black', 'winter']" in scraped.visible_text
    assert "DESCRIPTION: Soft & warm. Ribbed" in scraped.visible_text
    assert "OPTIONS: Size: S, M" in scraped.visible_text
    assert "VARIANTS:" in scraped.visible_text
    assert "S: 1499.00 INR (SKU SW-S)" in scraped.visible_text


def test_shopify_json_to_scraped_handles_missing_fields_and_bad_prices():
    scraped = scraper._shopify_json_to_scraped(
        "https://shop.example.com/products/minimal",
        {
            "title": "Minimal",
            "variants": [{"title": "One", "price": "not-a-number"}],
        },
    )

    assert scraped.raw_title == "Minimal"
    assert scraped.og_image is None
    assert scraped.json_ld_product is not None
    assert "offers" not in scraped.json_ld_product
    assert "DESCRIPTION: " in scraped.visible_text


def test_fetch_shopify_product_uses_the_json_endpoint(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_get(url: str, **kwargs):
        calls.append((url, kwargs))
        return _FakeResponse({"product": _product()})

    monkeypatch.setattr(scraper.requests, "get", fake_get)

    scraped = scraper._fetch_shopify_product(
        "https://bananaclub.co.in/products/black-turtle-neck-sweater"
    )

    assert scraped is not None
    assert scraped.raw_title == "Black Turtleneck Sweater"
    assert calls == [
        (
            "https://bananaclub.co.in/products/black-turtle-neck-sweater.json",
            {
                "timeout": settings.scrape_timeout_ms / 1000,
                "headers": {
                    "User-Agent": settings.scrape_user_agent,
                    "Accept": "application/json",
                },
            },
        )
    ]


def test_fetch_shopify_product_returns_none_for_non_shopify_urls(monkeypatch):
    def fail_get(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("requests.get should not be called")

    monkeypatch.setattr(scraper.requests, "get", fail_get)

    assert scraper._fetch_shopify_product("https://shop.example.com/collections/all") is None


@pytest.mark.parametrize(
    "response",
    [
        _FakeResponse(error=requests.HTTPError("404")),
        _FakeResponse(error=requests.ConnectionError("offline")),
        _FakeResponse(payload=None),
        _FakeResponse(payload={}),
        _FakeResponse(payload={"product": "not-a-dict"}),
    ],
)
def test_fetch_shopify_product_fails_quietly(monkeypatch, response):
    monkeypatch.setattr(scraper.requests, "get", lambda *a, **k: response)

    assert (
        scraper._fetch_shopify_product(
            "https://bananaclub.co.in/products/black-turtle-neck-sweater"
        )
        is None
    )
