"""Pytest setup.

settings.py fails fast on missing env vars AT IMPORT TIME (spec §6.3), so
dummy values must be set before any test imports the app — this module is
imported by pytest before test modules, which is exactly early enough.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-a-real-secret")
os.environ.setdefault("GOOGLE_MAPS_API_KEY", "test-key-not-a-real-secret")

import pytest
from fastapi.testclient import TestClient

# Recorded responses (Open-Meteo is keyless; Places is recorded too), kept
# at the app root so they ship in the container — tests never hit the
# network (spec §7), and MOCK_MODE=1 reuses the very same files at runtime.
from fixtures import FIXTURES_DIR, load_fixture
from tools import places_tools

assert FIXTURES_DIR.is_dir(), f"fixtures directory missing: {FIXTURES_DIR}"


@pytest.fixture()
def fake_weather_http(monkeypatch) -> None:
    """Swap the weather tools' single HTTP seam (_get_json) for fixtures.

    This is the mock that keeps every weather test offline; week 3's
    MOCK_MODE=1 hooks into the very same seam for live-run fallback."""
    from tools import weather_tools

    def _get_json(url: str, params: dict) -> dict:
        if "geocoding" in url:
            name = (params.get("name") or "").lower()
            if name == "denver":
                return load_fixture("geocode_denver")
            if name == "portland":
                return load_fixture("geocode_portland")
            return load_fixture("geocode_no_results")
        if "forecast" in url:
            return load_fixture("forecast_denver_2026-11-21")
        raise AssertionError(f"unexpected HTTP call in test: {url}")

    monkeypatch.setattr(weather_tools, "_get_json", _get_json)


@pytest.fixture()
def client() -> TestClient:
    # Imported here so the env vars above are set before settings.py's
    # import-time fail-fast ever runs.
    from main import app

    with TestClient(app) as c:
        yield c

# -- places fixtures (week 3) ------------------------------------------------
# HTTP is stubbed at _request_json (the module's single seam). The error
# tests instead stub httpx UNDERNEATH it, so the ToolError mapping is
# exercised against the real code path.


@pytest.fixture()
def places_data() -> SimpleNamespace:
    """The raw payloads these fixtures replay, for tests that mutate them."""
    return SimpleNamespace(
        search=SEARCH_PAYLOAD,
        details=DETAILS_PAYLOAD,
        reviews=REVIEWS_PAYLOAD,
        review_texts=REVIEW_TEXTS,
        digest=DIGEST_PAYLOAD,
        recorded_digest_id=RECORDED_DIGEST_ID,
    )


# -- places tools (week 3) ---------------------------------------------------
# HTTP is stubbed at _request_json (the module's single seam). The error
# tests instead stub httpx UNDERNEATH it, so the ToolError mapping is
# exercised against the real code path.


def _raw_place(
    pid: str,
    name: str,
    types: list[str],
    *,
    summary: str | None = None,
    price: str | None = None,
    rating: float = 4.5,
    count: int = 100,
    address: str = "1 Main St, Denver, CO 80202, USA",
    lat: float = 39.7,
    lng: float = -104.9,
    open_now: bool = True,
    accessible: bool | None = None,
) -> dict:
    """A Places-shaped raw payload, in the API's own nesting."""
    place = {
        "id": pid,
        "displayName": {"text": name, "languageCode": "en"},
        "formattedAddress": address,
        "location": {"latitude": lat, "longitude": lng},
        "rating": rating,
        "userRatingCount": count,
        "regularOpeningHours": {"openNow": open_now},
        "types": list(types),
    }
    if summary:
        place["editorialSummary"] = {"text": summary, "languageCode": "en"}
    if price:
        place["priceLevel"] = price
    if accessible is not None:
        place["accessibilityOptions"] = {"wheelchairAccessibleEntrance": accessible}
    return place


# Sushi first on purpose: a preference search must be able to reorder it.
SEARCH_PAYLOAD = {
    "places": [
        _raw_place("pid_sushi", "Sushi Ronin", ["restaurant", "sushi_restaurant"],
                   summary="Traditional sushi bar"),
        _raw_place("pid_city", "City O' City", ["restaurant", "vegetarian_restaurant"],
                   summary="Casual vegetarian diner and bar", price="PRICE_LEVEL_MODERATE"),
        _raw_place("pid_water", "Watercourse Foods", ["restaurant"],
                   summary="American comfort food", price="PRICE_LEVEL_MODERATE"),
        _raw_place("pid_park", "City Park", ["park"], summary="Green space with a lake"),
        _raw_place("pid_museum", "Denver Art Museum", ["museum", "art_museum"],
                   summary="Contemporary and Western art", price="PRICE_LEVEL_MODERATE",
                   rating=4.7, count=8000),
    ]
}

DETAILS_PAYLOAD = _raw_place(
    "pid_city", "City O' City",
    ["restaurant", "vegetarian_restaurant", "cafe"],
    summary="Casual vegetarian diner and bar",
    price="PRICE_LEVEL_MODERATE", rating=4.5, count=6362, accessible=True,
)

REVIEW_TEXTS = [
    "Best vegetarian food in Denver, huge portions and friendly staff.",
    "Great vibe but slow service on weekends, worth the wait though.",
    "Overpriced and noisy, the pasta was undercooked.",
]
REVIEWS_PAYLOAD = {
    **DETAILS_PAYLOAD,
    "reviews": [{"rating": 5, "text": {"text": t, "languageCode": "en"}} for t in REVIEW_TEXTS],
}

DIGEST_PAYLOAD = {
    "pros": ["Vegetarian-friendly menu", "Generous portions"],
    "cons": ["Slow service at peak times"],
    "sentiment": 0.7,
    "sample_quotes": ["huge portions"],
}

RECORDED_DIGEST_ID = "ChIJW-JPBdF4bIcRsVLMVFuXFRo"


@pytest.fixture()
def fake_places_http(monkeypatch) -> SimpleNamespace:
    """Swap the places tools' single HTTP seam for recorded payloads.

    Dispatches on the field mask — the details endpoint is the only one
    that ever asks for `reviews`, which is what keeps the two apart."""
    state = SimpleNamespace(
        search=SEARCH_PAYLOAD, details=DETAILS_PAYLOAD, reviews=REVIEWS_PAYLOAD, calls=[]
    )

    def _request_json(url, *, method="GET", body=None, headers=None, mock_keys=()):
        headers = headers or {}
        state.calls.append(SimpleNamespace(method=method, url=url, body=body, headers=headers))
        if method == "POST":
            return state.search
        return state.reviews if "reviews" in headers.get("X-Goog-FieldMask", "") else state.details

    monkeypatch.setattr(places_tools, "_request_json", _request_json)
    return state


class FakeLLM:
    """Stands in for genai.Client — only what _summarize touches."""

    def __init__(self, payload: dict | None = None, error: Exception | None = None) -> None:
        self.payload = payload or DIGEST_PAYLOAD
        self.error = error
        self.calls: list[dict] = []

    @property
    def models(self):
        return self

    def generate_content(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(parsed=None, text=json.dumps(self.payload))


@pytest.fixture()
def fake_llm(monkeypatch):
    def install(payload: dict | None = None, error: Exception | None = None) -> FakeLLM:
        fake = FakeLLM(payload, error)
        monkeypatch.setattr(places_tools, "_LLM_CLIENT", fake)
        return fake

    return install
