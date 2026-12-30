"""Places tools (spec §3.2): venue search, details, review digest.

Three registered tools — everything else in this module is support code:

  * find_venues(city, category, preferences, max_results) → list[Venue]
  * get_venue_details(place_id)                           → Venue
  * digest_reviews(place_id)                              → ReviewDigest

Design decisions worth defending in the walkthrough:

  * Places has NO dietary filter: "vegetarian" matching is a keyword
    heuristic over name/types/editorial summary, and every result is
    flagged `matched_by` so the coordinator never overclaims a match
    ("keyword" = a preference word was found in this venue's text,
    "none" = plain text-search hit, "fixture" = MOCK_MODE).
  * The two endpoints want DIFFERENT field masks. Text Search is
    `places.`-prefixed; Place Details is NOT. The wrong shape is a 400
    "Error expanding 'fields' parameter" (verified live, week 3).
  * `digest_reviews` runs a model call INSIDE a tool — nested LLM use —
    and therefore declares `@tool(timeout=...)`: measured Gemini flash
    JSON calls take 5–8s, past the 5s default (spec §4.1).
  * ToS: raw review text is never returned or persisted (spec §3.2).
    The reviews mask is separate from the details mask so ordinary
    detail lookups don't even fetch them, and the MOCK_MODE fixture is a
    recorded *digest*, not a recording of the reviews themselves.
  * _request_json is the module's ONE HTTP seam — tests monkeypatch it,
    and MOCK_MODE=1 swaps in a recorded fixture right at the top.
"""

from __future__ import annotations

import re
import time
from typing import Any

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

from fixtures import load_first
from settings import (
    GEMINI_API_KEY,
    GOOGLE_MAPS_API_KEY,
    MOCK_MODE,
    SPECIALIST_GEMINI_MODEL,
)
from tools.registry import ToolError, tool

# -- constants (spec §3.1/§3.2: explicit, never magic numbers) ---------------

SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
DETAILS_URL = "https://places.googleapis.com/v1/places/{place_id}"
HTTP_TIMEOUT = 5.0

MAX_RESULTS = 5        # hard cap regardless of what the LLM asks for (quota)
API_REVIEW_CAP = 5     # the API caps reviews per place; we don't choose it
DIGEST_TIMEOUT = 25.0  # nested LLM call: measured 5–8s, need headroom
LLM_BACKOFF = (2.0, 8.0)  # seconds; free-tier 429s, same shape as base.py

# Field masks — the asymmetry that costs a 400 if you get it wrong.
# Search responses are a `places` list (prefixed); the details endpoint
# returns a bare `Place` (unprefixed).
SEARCH_MASK = (
    "places.id,"
    "places.displayName,"
    "places.formattedAddress,"
    "places.location,"
    "places.priceLevel,"
    "places.rating,"
    "places.userRatingCount,"
    "places.regularOpeningHours.openNow,"  # sub-path: just the flag
    "places.editorialSummary,"
    "places.types"
)
# Ordinary detail lookups deliberately exclude `reviews` — see ToS note.
DETAILS_MASK = (
    "id,"
    "displayName,"
    "formattedAddress,"
    "location,"
    "priceLevel,"
    "rating,"
    "userRatingCount,"
    "regularOpeningHours,"
    "editorialSummary,"
    "types,"
    "accessibilityOptions"
)
# Only digest_reviews asks for reviews, and it consumes them in memory.
REVIEWS_MASK = "id,displayName,reviews"

# Preferences that are good SEARCH TERMS (Google understands them in a
# free-text query). Everything else still ranks locally but never rides
# along in the query — "budget-friendly" as a search term finds nothing.
QUERY_BOOST = (
    "vegetarian",
    "vegan",
    "gluten-free",
    "halal",
    "kosher",
    "outdoor",
    "family-friendly",
)

PLACE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Error reasons Google returns inside a 4xx body (probed live, week 3).
KEY_INVALID = "API_KEY_INVALID"
QUOTA_REASONS = ("RESOURCE_EXHAUSTED", "RATE_LIMIT_EXCEEDED", "USER_RATE_LIMIT_EXCEEDED")


# -- structured outputs (spec §1 principle 4) --------------------------------


class Venue(BaseModel):
    place_id: str
    name: str
    category: str                       # what we searched for
    address: str | None = None
    latitude: float | None = None       # budget planner's haversine needs these
    longitude: float | None = None
    price_level: str | None = None      # frequently absent — optional hint (§3.3)
    rating: float | None = None
    user_rating_count: int | None = None
    open_now: bool | None = None
    wheelchair_accessible: bool | None = None
    editorial_summary: str | None = None
    types: list[str] = []
    matched_by: str = "none"            # "keyword" | "none" | "fixture"


class ReviewDigest(BaseModel):
    place_id: str
    name: str
    pros: list[str]
    cons: list[str]
    sentiment: float                    # 0.0–1.0
    sample_quotes: list[str]
    review_count: int                   # how many reviews we actually saw


class _ReviewSummary(BaseModel):
    """What the LLM is asked to produce; place_id/name are bound by us."""

    pros: list[str]
    cons: list[str]
    sentiment: float
    sample_quotes: list[str]


# -- the one HTTP seam (tests monkeypatch this; MOCK_MODE hooks in here) -----


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _city_slug(city: str) -> str:
    """`"Denver, CO"` → `denver`: the state qualifier isn't part of the key.

    Recordings are keyed by bare city name so "Denver" and "Denver, CO"
    both hit the same fixture."""
    return _slug(str(city).split(",")[0])


def _mock(*keys: str) -> dict:
    """MOCK_MODE=1: first recorded fixture that matches, else ToolError.

    Keys are passed most-specific-first so callers can widen the search
    when they have a sensible broader recording (spec §7 case 4: keep the
    demo alive when quota dies mid-grading). An honest ToolError beats
    inventing data we never recorded — the coordinator degrades on it."""
    found = load_first(*keys)
    if found is not None:
        return found
    raise ToolError(
        "MOCK_MODE=1 has no recording for "
        + ", ".join(k for k in keys if k)
        + " — set MOCK_MODE=0 for a live call"
    )


def _http_error(exc: httpx.HTTPStatusError) -> str:
    """Turn a Places HTTP failure into a message the LLM can act on."""
    status = exc.response.status_code
    reason, message = _error_reason(exc.response)
    if reason == KEY_INVALID:
        return "GOOGLE_MAPS_API_KEY is not a valid Places API key"
    if reason in QUOTA_REASONS or status == 429:
        return f"Places API quota exceeded (HTTP {status}): {message}"
    if reason == "REQUEST_DENIED":
        return (
            f"Places API denied the request (HTTP {status}) — billing or the "
            "Places API (New) may not be enabled on this project"
        )
    return f"Places API returned HTTP {status}: {message or reason or 'unknown error'}"


def _error_reason(response: httpx.Response) -> tuple[str, str]:
    """Pull {reason, message} out of Google's standard error envelope."""
    try:
        error = response.json().get("error") or {}
    except ValueError:
        return "", ""
    details = error.get("details") or []
    reason = next(
        (str(d.get("reason") or "") for d in details if isinstance(d, dict) and d.get("reason")),
        "",
    )
    return reason, str(error.get("message") or "").strip()


def _request_json(
    url: str,
    *,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    mock_keys: tuple[str, ...] = (),
) -> dict:
    """Perform a Places request. NEVER raises anything but ToolError."""
    if MOCK_MODE:
        return _mock(*mock_keys)
    request_headers = {"X-Goog-Api-Key": GOOGLE_MAPS_API_KEY, **(headers or {})}
    try:
        if method == "POST":
            response = httpx.post(
                url, json=body, headers=request_headers, timeout=HTTP_TIMEOUT
            )
        else:
            response = httpx.get(url, headers=request_headers, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise ToolError(_http_error(exc)) from None
    except httpx.HTTPError as exc:
        raise ToolError(f"Places API unreachable ({type(exc).__name__}: {exc})") from None
    except ValueError as exc:
        raise ToolError(f"Places API returned invalid JSON: {exc}") from None


# -- response → models -------------------------------------------------------


def _text(field: dict | None) -> str | None:
    """Places wraps strings as {text, languageCode}."""
    if isinstance(field, dict):
        return field.get("text") or None
    return field or None


def _venue(place: dict, category: str, preferences: list[str], mock: bool) -> Venue:
    location = place.get("location") or {}
    accessibility = place.get("accessibilityOptions") or {}
    hours = place.get("regularOpeningHours") or {}
    matched = _matched_by(place, preferences)
    return Venue(
        place_id=str(place.get("id") or ""),
        name=_text(place.get("displayName")) or "(unnamed venue)",
        category=category,
        address=place.get("formattedAddress"),
        latitude=location.get("latitude"),
        longitude=location.get("longitude"),
        price_level=place.get("priceLevel"),
        rating=place.get("rating"),
        user_rating_count=place.get("userRatingCount"),
        open_now=hours.get("openNow"),
        wheelchair_accessible=accessibility.get("wheelchairAccessibleEntrance"),
        editorial_summary=_text(place.get("editorialSummary")),
        types=[str(t) for t in place.get("types") or []],
        matched_by="fixture" if mock else matched,
    )


def _haystack(place: dict) -> str:
    """Everything a preference word could plausibly appear in."""
    fields = [
        _text(place.get("displayName")),
        _text(place.get("editorialSummary")),
        place.get("formattedAddress"),
        " ".join(str(t) for t in place.get("types") or []),
    ]
    return " ".join(f for f in fields if f).lower()


def _matched_by(place: dict, preferences: list[str]) -> str:
    """Did any preference word show up in this venue's own text?

    A keyword hit is NOT a dietary filter — it's the honest best we can
    do, which is exactly why the flag exists (spec §3.2)."""
    if not preferences:
        return "none"
    hay = _haystack(place)
    return "keyword" if any(p.lower() in hay for p in preferences) else "none"


def _rank(venue: Venue, preferences: list[str]) -> tuple[int, ...]:
    """Sort key: preference hits first, then Google's relevance order.

    Python's sort is stable, so venues with the same hit count keep the
    order the API returned them in — its own relevance ranking survives."""
    hay = " ".join(
        f for f in (
            venue.name,
            venue.editorial_summary,
            venue.address,
            " ".join(venue.types),
        ) if f
    ).lower()
    return (-(sum(1 for p in preferences if p.lower() in hay)),)


def _check_place_id(place_id: str) -> str:
    """Place IDs go straight into a URL path — validate before building it."""
    value = str(place_id or "").strip()
    if not PLACE_ID_RE.fullmatch(value or ""):
        raise ToolError(f"invalid place_id {place_id!r}: expected an opaque Places ID")
    return value


# -- tools (spec §3.2) -------------------------------------------------------


@tool
def find_venues(
    city: str,
    category: str,
    preferences: list[str],
    max_results: int = MAX_RESULTS,
) -> list[Venue]:
    """Find venues of `category` ("restaurant", "park", "museum", ...) in
    `city`, ranked by how many of `preferences` (["vegetarian", ...]) show
    up in each venue's own name/description/types.

    Places has no dietary filter, so matching is a keyword heuristic:
    each result carries matched_by="keyword" (a preference word was
    found), "none" (plain text-search hit) or "fixture" (MOCK_MODE).
    Results are hard-capped at 5 regardless of max_results."""
    if not str(city or "").strip():
        raise ToolError("city is required, e.g. \"Denver, CO\"")
    if not str(category or "").strip():
        raise ToolError("category is required, e.g. \"restaurant\"")

    preferences = [str(p).strip() for p in preferences or [] if str(p).strip()]
    try:
        limit = max(1, min(int(max_results), MAX_RESULTS))
    except (TypeError, ValueError):
        limit = MAX_RESULTS

    boost = [p for p in preferences if p.lower() in QUERY_BOOST]
    text_query = " ".join([*boost, str(category).strip(), "in", str(city).strip()])

    data = _request_json(
        SEARCH_URL,
        method="POST",
        body={"textQuery": text_query, "pageSize": MAX_RESULTS},
        headers={
            "Content-Type": "application/json",
            "X-Goog-FieldMask": SEARCH_MASK,
        },
        mock_keys=(f"search_{_slug(category)}_{_city_slug(city)}",),
    )
    places = data.get("places") or []
    if not places:
        raise ToolError(
            f"no venues matching {category!r} in {city!r} — try a different "
            "category or a wider area"
        )

    venues = [_venue(p, str(category).strip(), preferences, MOCK_MODE) for p in places]
    venues.sort(key=lambda v: _rank(v, preferences))
    return venues[:limit]


@tool
def get_venue_details(place_id: str) -> Venue:
    """Hours, price level, rating and wheelchair accessibility for one
    venue, by the place_id find_venues returned. Never returns reviews —
    digest_reviews is the only tool that reads them (spec §3.2 ToS note)."""
    pid = _check_place_id(place_id)
    data = _request_json(
        DETAILS_URL.format(place_id=pid),
        headers={"X-Goog-FieldMask": DETAILS_MASK},
        mock_keys=(f"details_{pid}",),
    )
    if not data.get("id"):
        raise ToolError(f"Places returned no details for place_id {pid!r}")
    types = [str(t) for t in data.get("types") or []]
    return _venue(data, category=types[0] if types else "venue",
                  preferences=[], mock=MOCK_MODE)


def _is_rate_limit(exc: Exception) -> bool:
    # Mirrors agents/base.py's predicate on purpose: tools must not import
    # from agents/ (that direction would invert the dependency).
    return (
        getattr(exc, "code", None) == 429
        or "RESOURCE_EXHAUSTED" in str(exc)
        or "429" in str(exc)
    )


_LLM_CLIENT: Any = None


def _llm() -> Any:
    """Lazy singleton so importing this module never needs a live key."""
    global _LLM_CLIENT
    if _LLM_CLIENT is None:
        _LLM_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
    return _LLM_CLIENT


def _summarize(name: str, reviews: list[dict]) -> _ReviewSummary:
    """The nested LLM call: raw reviews in, validated digest out.

    This is what makes digest_reviews the flagship custom tool — an LLM
    used *inside* a tool, returning constrained structured output."""
    quotes = []
    for review in reviews:
        body = review.get("text")
        text = body.get("text") if isinstance(body, dict) else body
        if text:
            quotes.append(str(text))

    prompt = (
        "You are summarizing customer reviews of a single venue. "
        "Return ONLY a JSON object with keys: pros (array of strings), "
        "cons (array of strings), sentiment (number from 0 to 1, where "
        "0.5 is mixed), sample_quotes (array of short verbatim excerpts, "
        "max 3, each under 20 words). Be specific and neutral; do not "
        "invent anything that is not in the reviews.\n\n"
        f"Venue: {name}\nReviews:\n" + "\n".join(f"- {q}" for q in quotes)
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=_ReviewSummary,
    )

    last: Exception | None = None
    for attempt in range(len(LLM_BACKOFF) + 1):
        try:
            response = _llm().models.generate_content(
                model=SPECIALIST_GEMINI_MODEL, contents=prompt, config=config
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, _ReviewSummary):
                return parsed
            return _ReviewSummary.model_validate_json(response.text or "")
        except Exception as exc:  # noqa: BLE001 - retried, then surfaced as ToolError
            last = exc
            if attempt < len(LLM_BACKOFF) and _is_rate_limit(exc):
                # Sync tools run in a worker thread (asyncio.to_thread), so a
                # plain sleep never blocks the event loop.
                time.sleep(LLM_BACKOFF[attempt])
                continue
            break
    raise ToolError(f"review summarization failed: {type(last).__name__}: {last}") from None


@tool(timeout=DIGEST_TIMEOUT)
def digest_reviews(place_id: str) -> ReviewDigest:
    """Summarize a venue's reviews into {pros, cons, sentiment,
    sample_quotes} using a small model call inside the tool.

    Raw review text is never returned or stored (spec §3.2 ToS note) —
    only the digest leaves this tool. Raises TOOL_ERROR when a venue has
    no reviews yet, so the caller can skip it."""
    pid = _check_place_id(place_id)

    if MOCK_MODE:
        data = _mock(f"digest_{pid}")
        return ReviewDigest.model_validate({**data, "place_id": pid})

    data = _request_json(
        DETAILS_URL.format(place_id=pid),
        headers={"X-Goog-FieldMask": REVIEWS_MASK},
    )
    name = _text(data.get("displayName")) or "(unnamed venue)"
    reviews = [r for r in data.get("reviews") or [] if isinstance(r, dict)]
    if not reviews:
        raise ToolError(f"{name} has no reviews yet — skip it and move on")

    # Trim to what we were given; the API's own cap is not our setting.
    summary = _summarize(name, reviews[:API_REVIEW_CAP])
    return ReviewDigest(
        place_id=pid,
        name=name,
        pros=summary.pros,
        cons=summary.cons,
        sentiment=max(0.0, min(1.0, float(summary.sentiment))),
        sample_quotes=summary.sample_quotes,
        review_count=min(len(reviews), API_REVIEW_CAP),
    )
