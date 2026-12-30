"""Unit tests for the tool layer: schema generation + error-as-data,
plus the week-2 weather tools (mocked HTTP, zero network — spec §7)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import BaseModel

from fixtures import fixture_names, load_fixture
from settings import SPECIALIST_GEMINI_MODEL
from tools import places_tools, weather_tools
from tools.budget_tools import build_itinerary, validate_budget
from tools.places_tools import (
    DETAILS_MASK,
    DIGEST_TIMEOUT,
    digest_reviews,
    find_venues,
    get_venue_details,
)
from tools.registry import DEFAULT_TIMEOUT, ToolError, ToolRegistry, tool
from tools.weather_tools import (
    ForecastResult,
    HourlyCondition,
    classify_activity_feasibility,
    get_forecast,
)


# Module-level on purpose: `from __future__ import annotations` makes
# return annotations lazy strings, and get_type_hints() resolves them
# against MODULE globals — a model defined inside a test function isn't
# visible there (real tools always use module-level models, same as this).
# Named ToyVenue so it can't be confused with places_tools.Venue below.
class ToyVenue(BaseModel):
    name: str


@tool
def shout(text: str, times: int = 1) -> str:
    """Repeat text."""
    return text * times


def test_schema_shape() -> None:
    schema = shout.schema()
    assert schema["name"] == "shout"
    assert schema["description"] == "Repeat text."
    assert schema["parameters"]["type"] == "object"


def test_required_vs_defaulted_params() -> None:
    params = shout.parameters
    assert params["required"] == ["text"]
    assert params["properties"]["text"] == {"type": "string"}
    assert params["properties"]["times"]["type"] == "integer"
    assert params["properties"]["times"]["default"] == 1


def test_execute_wraps_non_dict_results() -> None:
    assert shout.execute({"text": "ha", "times": 2}) == {"result": "haha"}


def test_tool_error_becomes_data() -> None:
    @tool
    def always_fails() -> str:
        """Fails on purpose."""
        raise ToolError("no venues matched")

    assert always_fails.execute({}) == {
        "error": "TOOL_ERROR",
        "message": "no venues matched",
    }


def test_unexpected_exception_becomes_data() -> None:
    @tool
    def buggy() -> str:
        """Raises something unexpected."""
        raise ValueError("kaboom")

    assert buggy.execute({}) == {
        "error": "TOOL_ERROR",
        "message": "ValueError: kaboom",
    }


def test_bad_arguments_become_data() -> None:
    assert shout.execute({})["error"] == "TOOL_ERROR"
    assert shout.execute({"nope": 1})["error"] == "TOOL_ERROR"


def test_registry_unknown_tool() -> None:
    registry = ToolRegistry([shout])
    assert registry.execute("does_not_exist", {}) == {
        "error": "TOOL_ERROR",
        "message": "unknown tool: does_not_exist",
    }


def test_registry_duplicate_name_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([shout, shout])


def test_registry_schemas_list() -> None:
    registry = ToolRegistry([shout])
    assert len(registry) == 1
    assert [s["name"] for s in registry.schemas()] == ["shout"]


def test_list_annotations_map_to_arrays() -> None:
    @tool
    def takes_list(items: list[str]) -> str:
        """Takes a list."""
        return str(len(items))

    # NB: the property is *named* "items"; its schema is an array whose
    # own "items" key describes the element type.
    array_schema = takes_list.parameters["properties"]["items"]
    assert array_schema["type"] == "array"
    assert array_schema["items"] == {"type": "string"}
    assert takes_list.parameters["required"] == ["items"]


def test_list_of_models_is_normalized_to_json() -> None:
    """find_venues returns list[Venue] — the payload must be plain JSON,
    not live Pydantic instances (spec §1 principle 4)."""
    @tool
    def find_venues(city: str) -> list[ToyVenue]:
        """Return venues."""
        return [ToyVenue(name="A"), ToyVenue(name="B")]

    payload = find_venues.execute({"city": "Denver"})
    assert payload == {"result": [{"name": "A"}, {"name": "B"}]}
    json.dumps(payload)  # must not raise TypeError


def test_nested_models_inside_dicts_are_normalized() -> None:
    class Inner(BaseModel):
        value: int

    @tool
    def outer() -> dict:
        """Nest a model."""
        return {"inner": Inner(value=1), "items": [Inner(value=2)]}

    # A dict is already a FunctionResponse payload, so it is not wrapped
    # in "result" — but the models inside must still be dumped.
    assert outer.execute({}) == {"inner": {"value": 1}, "items": [{"value": 2}]}


def test_tool_default_timeout_is_five_seconds() -> None:
    assert shout.timeout == DEFAULT_TIMEOUT == 5.0


def test_tool_decorator_accepts_a_timeout_override() -> None:
    @tool(timeout=20)
    def slow() -> str:
        """Does something slow."""
        return "done"

    assert slow.timeout == 20.0
    assert ToolRegistry([slow]).timeout_for("slow") == 20.0


def test_timeout_for_unknown_tool_falls_back_to_default() -> None:
    assert ToolRegistry([shout]).timeout_for("missing") == DEFAULT_TIMEOUT
    assert ToolRegistry().timeout_for("missing") == DEFAULT_TIMEOUT


# -- weather tools (week 2) --------------------------------------------------
# All HTTP goes through the fake_weather_http fixture (conftest.py); these
# tests would fail the moment anything tried to reach the network.


def denver_today():
    """Reference 'today' in the city's own timezone — get_forecast judges
    past/horizon dates city-locally, so the tests must too, or the
    boundary cases would flip depending on the hour the suite runs."""
    return datetime.now(ZoneInfo("America/Denver")).date()


def future_date(days: int = 3) -> str:
    return (denver_today() + timedelta(days=days)).isoformat()


def make_hour(hour: int, temp: float = 20.0, prob: float = 10.0,
              wind: float = 10.0) -> HourlyCondition:
    return HourlyCondition(
        time=f"2026-11-21T{hour:02d}:00",
        temperature_c=temp,
        precipitation_probability=prob,
        precipitation_mm=0.0,
        wind_kmh=wind,
        weather_code=0,
    )


def make_forecast(hours: list[HourlyCondition]) -> ForecastResult:
    return ForecastResult(
        location="Denver, CO",
        resolved="Denver, Colorado, United States",
        latitude=39.73915,
        longitude=-104.9847,
        timezone="America/Denver",
        date="2026-11-21",
        hourly=hours,
    )


def classify(forecast: ForecastResult | dict | str, activity: str) -> dict:
    return classify_activity_feasibility.execute(
        {"forecast": forecast, "activity": activity}
    )


def test_get_forecast_happy_path(fake_weather_http) -> None:
    target = future_date()
    payload = get_forecast.execute({"location": "Denver, CO", "date": target})
    assert payload["timezone"] == "America/Denver"          # IANA from the API
    assert payload["resolved"].startswith("Denver, Colorado")
    assert payload["date"] == target
    assert len(payload["hourly"]) == 24
    # Recorded fixture values (2026-11-21, city-local noon):
    assert payload["hourly"][12]["temperature_c"] == 8.1
    assert payload["hourly"][12]["time"] == "2026-11-21T12:00"


def test_bare_denver_resolves_by_population_dominance(fake_weather_http) -> None:
    """The flagship query says plain "Denver": the dominant population
    resolves it silently (DOMINANCE_RATIO), no clarification round-trip."""
    payload = get_forecast.execute({"location": "Denver", "date": future_date()})
    assert payload["resolved"].startswith("Denver, Colorado")


def test_bare_portland_is_ambiguous_and_lists_candidates(fake_weather_http) -> None:
    """Spec §3.1 edge case: "Portland" without a state returns candidates
    rather than guessing."""
    payload = get_forecast.execute({"location": "Portland", "date": future_date()})
    assert payload["error"] == "TOOL_ERROR"
    assert "ambiguous" in payload["message"]
    assert "Portland, Oregon" in payload["message"]
    assert "Portland, Maine" in payload["message"]
    assert "Ask the user" in payload["message"]


def test_qualifier_disambiguates(fake_weather_http) -> None:
    payload = get_forecast.execute(
        {"location": "Portland, Oregon", "date": future_date()}
    )
    assert payload["resolved"].startswith("Portland, Oregon")


def test_qualifier_matching_none_lists_the_candidates(fake_weather_http) -> None:
    """Word-prefix matching misses on "NY"; the error still hands the
    coordinator candidates instead of a wrong guess."""
    payload = get_forecast.execute({"location": "Portland, NY", "date": future_date()})
    assert payload["error"] == "TOOL_ERROR"
    assert "matches none of" in payload["message"]
    assert "Portland, Oregon" in payload["message"]


def test_unknown_location_is_tool_error(fake_weather_http) -> None:
    payload = get_forecast.execute(
        {"location": "Gotham City", "date": future_date()}
    )
    assert payload["error"] == "TOOL_ERROR"
    assert "unknown location" in payload["message"]


def test_past_date_rejected(fake_weather_http) -> None:
    yesterday = (denver_today() - timedelta(days=1)).isoformat()
    payload = get_forecast.execute({"location": "Denver, CO", "date": yesterday})
    assert payload["error"] == "TOOL_ERROR"
    assert "in the past" in payload["message"]


def test_beyond_horizon_rejected(fake_weather_http) -> None:
    too_far = (denver_today() + timedelta(days=17)).isoformat()
    payload = get_forecast.execute({"location": "Denver, CO", "date": too_far})
    assert payload["error"] == "TOOL_ERROR"
    assert "16-day forecast horizon" in payload["message"]


def test_horizon_boundary_still_allowed(fake_weather_http) -> None:
    edge = (denver_today() + timedelta(days=16)).isoformat()
    payload = get_forecast.execute({"location": "Denver, CO", "date": edge})
    assert payload["date"] == edge


def test_invalid_date_format_rejected(fake_weather_http) -> None:
    payload = get_forecast.execute({"location": "Denver, CO", "date": "next Tuesday"})
    assert payload["error"] == "TOOL_ERROR"
    assert "YYYY-MM-DD" in payload["message"]


def test_http_transport_failure_becomes_error_payload(monkeypatch) -> None:
    def raise_connect(*args, **kwargs):
        raise httpx.ConnectError("dns down")

    monkeypatch.setattr(weather_tools.httpx, "get", raise_connect)
    payload = get_forecast.execute({"location": "Denver, CO", "date": future_date()})
    assert payload["error"] == "TOOL_ERROR"
    assert "unreachable" in payload["message"]


def test_http_500_becomes_error_payload(monkeypatch) -> None:
    request = httpx.Request("GET", weather_tools.FORECAST_URL)
    monkeypatch.setattr(
        weather_tools.httpx, "get",
        lambda *args, **kwargs: httpx.Response(500, request=request),
    )
    payload = get_forecast.execute({"location": "Denver, CO", "date": future_date()})
    assert payload["error"] == "TOOL_ERROR"
    assert "HTTP 500" in payload["message"]


def test_invalid_json_becomes_error_payload(monkeypatch) -> None:
    request = httpx.Request("GET", weather_tools.GEOCODING_URL)
    monkeypatch.setattr(
        weather_tools.httpx, "get",
        lambda *args, **kwargs: httpx.Response(200, content=b"<html>", request=request),
    )
    payload = get_forecast.execute({"location": "Denver, CO", "date": future_date()})
    assert payload["error"] == "TOOL_ERROR"
    assert "invalid JSON" in payload["message"]


# -- classify_activity_feasibility (pure rules, no HTTP) --------------------


def test_mild_day_is_feasible_for_outdoor() -> None:
    forecast = make_forecast([make_hour(h) for h in range(24)])
    result = classify(forecast.model_dump(), "sightseeing walk")
    assert result["feasible"] is True
    assert "outdoor" in result["reason"]


def test_all_day_rain_vetoes_outdoor() -> None:
    forecast = make_forecast([make_hour(h, prob=95.0) for h in range(24)])
    result = classify(forecast.model_dump(), "sightseeing walk")
    assert result["feasible"] is False
    assert "infeasible" in result["reason"]
    assert "95%" in result["reason"]


def test_indoor_activity_survives_the_rain() -> None:
    forecast = make_forecast([make_hour(h, prob=95.0, temp=1.0) for h in range(24)])
    result = classify(forecast.model_dump(), "museum visit")
    assert result["feasible"] is True
    assert "indoor" in result["reason"]


def test_thresholds_differ_per_activity_class() -> None:
    # 42 km/h wind: within outdoor's 45 but over hiking's 40 — the class
    # constants are what decide, not the activity string itself.
    forecast = make_forecast([make_hour(h, wind=42.0) for h in range(24)])
    assert classify(forecast.model_dump(), "sightseeing walk")["feasible"] is True
    assert classify(forecast.model_dump(), "hiking")["feasible"] is False


def test_beach_needs_warmth_that_hiking_does_not() -> None:
    forecast = make_forecast([make_hour(h, temp=15.0) for h in range(24)])
    assert classify(forecast.model_dump(), "hiking")["feasible"] is True
    assert classify(forecast.model_dump(), "beach day")["feasible"] is False


def test_nighttime_cold_does_not_veto_daytime_plan() -> None:
    hours = [
        make_hour(h, temp=-10.0 if not 9 <= h <= 18 else 20.0)
        for h in range(24)
    ]
    result = classify(make_forecast(hours).model_dump(), "sightseeing walk")
    assert result["feasible"] is True
    assert "10/10 daytime hours" in result["reason"]


def test_unfavorable_hour_budget_boundary() -> None:
    def forecast_with_n_bad(n: int) -> ForecastResult:
        hours = [
            make_hour(h, prob=95.0 if 9 <= h < 9 + n else 10.0)
            for h in range(24)
        ]
        return make_forecast(hours)

    # 3 bad daytime hours == MAX_UNFAVORABLE_HOURS → still feasible...
    assert classify(forecast_with_n_bad(3).model_dump(), "walk")["feasible"] is True
    # ...4 tips it over.
    assert classify(forecast_with_n_bad(4).model_dump(), "walk")["feasible"] is False


def test_partial_day_reports_feasible_and_infeasible_hours() -> None:
    """Spec §10.1 session 6: morning fine, afternoon rain keeps its window."""
    hours = [make_hour(h, prob=95.0 if h >= 13 else 10.0) for h in range(24)]
    result = classify(make_forecast(hours).model_dump(), "sightseeing walk")
    assert result["feasible"] is False  # 6 of 10 daytime hours breach
    assert result["feasible_hours"] == [f"{h:02d}:00" for h in range(9, 13)]
    assert result["infeasible_hours"] == [f"{h:02d}:00" for h in range(13, 19)]
    assert "infeasible" in result["reason"]  # old explanation still intact


def test_indoor_feasibility_lists_all_daytime_hours_as_feasible() -> None:
    hours = [make_hour(h, prob=95.0) for h in range(24)]
    result = classify(make_forecast(hours).model_dump(), "museum visit")
    assert result["feasible_hours"] == [f"{h:02d}:00" for h in range(9, 19)]
    assert result["infeasible_hours"] == []


def test_classify_rejects_json_string_forecast() -> None:
    """Spec §3.1: the forecast arg is structured, NOT a JSON string."""
    result = classify('{"timezone": "America/Denver"}', "walk")
    assert result["error"] == "TOOL_ERROR"
    assert "not a JSON string" in result["message"]


def test_classify_rejects_malformed_forecast_payload() -> None:
    result = classify({"nope": 1}, "walk")
    assert result["error"] == "TOOL_ERROR"
    assert "ForecastResult schema" in result["message"]


# -- registry × pydantic: the LLM sees the structured shape -----------------


def test_pydantic_params_expose_object_schemas() -> None:
    params = get_forecast.schema()["parameters"]
    assert params["properties"]["location"] == {"type": "string"}
    assert params["required"] == ["location", "date"]

    forecast_prop = classify_activity_feasibility.schema()["parameters"][
        "properties"
    ]["forecast"]
    assert forecast_prop["type"] == "object"
    hourly = forecast_prop["properties"]["hourly"]
    assert hourly["type"] == "array"
    assert hourly["items"]["type"] == "object"
    assert "temperature_c" in hourly["items"]["properties"]




def venues_of(payload: dict) -> list[dict]:
    assert "error" not in payload, payload
    return payload["result"]


# -- find_venues -------------------------------------------------------------


def test_find_venues_returns_structured_venues(fake_places_http) -> None:
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant", "preferences": []}
    )
    venues = venues_of(payload)
    assert len(venues) == 5
    first = venues[0]
    assert first["place_id"] == "pid_sushi"
    assert first["name"] == "Sushi Ronin"
    assert first["category"] == "restaurant"
    # lat/lng ride along: the week-4 budget planner needs them for haversine.
    assert first["latitude"] == 39.7
    assert first["longitude"] == -104.9
    assert first["matched_by"] == "none"


def test_find_venues_ranks_preference_matches_first(fake_places_http) -> None:
    """No dietary filter exists upstream (spec §3.2) — the keyword
    heuristic is what promotes City O' City to the top."""
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant",
         "preferences": ["vegetarian", "budget-friendly"]}
    )
    venues = venues_of(payload)
    assert venues[0]["place_id"] == "pid_city"
    assert venues[0]["matched_by"] == "keyword"
    assert venues[1]["matched_by"] == "none"


def test_find_venues_hard_caps_at_five(fake_places_http, places_data) -> None:
    fake_places_http.search = {"places": places_data.search["places"] * 2}  # 10 back
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant",
         "preferences": [], "max_results": 50}
    )
    assert len(venues_of(payload)) == 5


def test_find_venues_boosts_only_known_search_terms(fake_places_http) -> None:
    """QUERY_BOOST terms ride along in the query; "budget-friendly" would
    only poison Google's relevance ranking, so it ranks locally instead."""
    find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant",
         "preferences": ["vegetarian", "budget-friendly"]}
    )
    query = fake_places_http.calls[0].body["textQuery"]
    assert query == "vegetarian restaurant in Denver, CO"


def test_find_venues_requires_city_and_category(fake_places_http) -> None:
    assert find_venues.execute({"city": "  ", "category": "restaurant",
                                "preferences": []})["error"] == "TOOL_ERROR"
    assert find_venues.execute({"city": "Denver", "category": "",
                                "preferences": []})["error"] == "TOOL_ERROR"
    assert fake_places_http.calls == []  # rejected before any HTTP


def test_find_venues_no_results_is_tool_error(fake_places_http) -> None:
    fake_places_http.search = {"places": []}
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant", "preferences": []}
    )
    assert payload == {
        "error": "TOOL_ERROR",
        "message": payload["message"],
    }
    assert "no venues matching 'restaurant'" in payload["message"]


def test_find_venues_survives_a_bad_max_results(fake_places_http) -> None:
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant",
         "preferences": [], "max_results": "lots"}
    )
    assert len(venues_of(payload)) == 5


# -- get_venue_details -------------------------------------------------------


def test_details_field_mask_is_unprefixed(fake_places_http) -> None:
    """Regression guard: Text Search wants `places.`-prefixed masks,
    Place Details must NOT be prefixed — the prefixed form is a 400
    "Error expanding 'fields' parameter" (verified live, week 3)."""
    get_venue_details.execute({"place_id": "pid_city"})
    mask = fake_places_http.calls[0].headers["X-Goog-FieldMask"]
    assert mask == DETAILS_MASK
    assert not mask.startswith("places.")
    assert "places." not in mask


def test_details_never_fetches_reviews(fake_places_http) -> None:
    """ToS: raw review text is read by exactly one tool, in memory."""
    get_venue_details.execute({"place_id": "pid_city"})
    assert "reviews" not in fake_places_http.calls[0].headers["X-Goog-FieldMask"]


def test_get_venue_details_maps_hours_price_and_access(fake_places_http) -> None:
    payload = get_venue_details.execute({"place_id": "pid_city"})
    assert payload == {
        "place_id": "pid_city",
        "name": "City O' City",
        "category": "restaurant",  # first of the returned types
        "address": "1 Main St, Denver, CO 80202, USA",
        "latitude": 39.7,
        "longitude": -104.9,
        "price_level": "PRICE_LEVEL_MODERATE",
        "rating": 4.5,
        "user_rating_count": 6362,
        "open_now": True,
        "wheelchair_accessible": True,
        "editorial_summary": "Casual vegetarian diner and bar",
        "types": ["restaurant", "vegetarian_restaurant", "cafe"],
        "matched_by": "none",
    }


def test_place_id_is_validated_before_it_reaches_the_url(fake_places_http) -> None:
    for bad in ("../../etc/passwd", "pid city", "", "a" * 65):
        payload = get_venue_details.execute({"place_id": bad})
        assert payload["error"] == "TOOL_ERROR", bad
        assert "invalid place_id" in payload["message"]
    assert fake_places_http.calls == []


# -- digest_reviews ----------------------------------------------------------


def test_digest_reviews_returns_a_validated_digest(fake_places_http, fake_llm, places_data) -> None:
    llm = fake_llm()
    payload = digest_reviews.execute({"place_id": "pid_city"})
    assert payload == {
        "place_id": "pid_city",
        "name": "City O' City",
        **places_data.digest,
        "review_count": 3,
    }
    assert 0.0 <= payload["sentiment"] <= 1.0
    # The nested call got the raw reviews, a neutral instruction, and JSON mode.
    request = llm.calls[0]
    assert "Best vegetarian food in Denver" in request["contents"]
    assert request["config"].response_mime_type == "application/json"
    assert request["model"] == SPECIALIST_GEMINI_MODEL  # nested call uses the small model


def test_digest_reviews_never_returns_raw_review_text(fake_places_http, fake_llm, places_data) -> None:
    fake_llm()
    payload = digest_reviews.execute({"place_id": "pid_city"})
    blob = json.dumps(payload)
    for text in places_data.review_texts:
        assert text not in blob, "raw review text escaped the digest (spec §3.2)"


def test_digest_reviews_without_reviews_is_tool_error(fake_places_http, fake_llm, places_data) -> None:
    fake_places_http.reviews = {**places_data.details, "reviews": []}
    payload = digest_reviews.execute({"place_id": "pid_city"})
    assert payload["error"] == "TOOL_ERROR"
    assert "no reviews yet" in payload["message"]
    assert fake_llm().calls == []  # never bothers the model


def test_digest_reviews_llm_failure_becomes_tool_error(fake_places_http, fake_llm) -> None:
    fake_llm(error=RuntimeError("model exploded"))
    payload = digest_reviews.execute({"place_id": "pid_city"})
    assert payload["error"] == "TOOL_ERROR"
    assert "model exploded" in payload["message"]


def test_digest_reviews_clamps_sentiment(fake_places_http, fake_llm, places_data) -> None:
    fake_llm(payload={**places_data.digest, "sentiment": 42.0})
    payload = digest_reviews.execute({"place_id": "pid_city"})
    assert payload["sentiment"] == 1.0


def test_digest_reviews_claims_a_longer_timeout_than_the_default() -> None:
    """Spec §4.1's 5s default would kill the nested LLM call: measured
    Gemini flash JSON responses land at 5–8s (week 3)."""
    assert digest_reviews.timeout == DIGEST_TIMEOUT > DEFAULT_TIMEOUT


# -- HTTP error mapping (real _request_json, stubbed httpx) ------------------


def _response(status: int, payload: dict, method: str = "GET") -> httpx.Response:
    request = httpx.Request(method, "https://places.googleapis.com/v1/places:searchText")
    return httpx.Response(status, json=payload, request=request)


def test_quota_error_maps_to_a_usable_message(monkeypatch) -> None:
    err = _response(429, {"error": {"code": 429, "message": "quota",
                                    "status": "RESOURCE_EXHAUSTED",
                                    "details": [{"reason": "RESOURCE_EXHAUSTED"}]}})
    monkeypatch.setattr(places_tools.httpx, "post", lambda *a, **k: err)
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant", "preferences": []}
    )
    assert payload["error"] == "TOOL_ERROR"
    assert "quota exceeded" in payload["message"]


def test_invalid_api_key_maps_to_a_clear_message(monkeypatch) -> None:
    err = _response(400, {"error": {"code": 400, "message": "API key not valid.",
                                    "status": "INVALID_ARGUMENT",
                                    "details": [{"reason": "API_KEY_INVALID"}]}})
    monkeypatch.setattr(places_tools.httpx, "get", lambda *a, **k: err)
    payload = get_venue_details.execute({"place_id": "pid_city"})
    assert payload["message"] == "GOOGLE_MAPS_API_KEY is not a valid Places API key"


def test_unreachable_api_becomes_error_data(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise httpx.ConnectError("no route to host")

    monkeypatch.setattr(places_tools.httpx, "post", boom)
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "restaurant", "preferences": []}
    )
    assert payload["error"] == "TOOL_ERROR"
    assert "unreachable" in payload["message"]


# -- MOCK_MODE: the spec §7 case-4 insurance policy --------------------------


def test_mock_mode_serves_a_recorded_search_with_no_http(monkeypatch) -> None:
    monkeypatch.setattr(places_tools, "MOCK_MODE", True)

    def no_http(*args, **kwargs):
        raise AssertionError("MOCK_MODE must not touch the network")

    monkeypatch.setattr(places_tools.httpx, "post", no_http)
    payload = find_venues.execute(
        {"city": "Denver, CO", "category": "museum", "preferences": []}
    )
    venues = venues_of(payload)
    assert len(venues) == 5
    assert all(v["matched_by"] == "fixture" for v in venues)
    assert venues[0]["name"] == "Denver Art Museum"


def test_mock_mode_key_ignores_the_state_qualifier(monkeypatch) -> None:
    """"Denver" and "Denver, CO" must hit the same recording — the state
    isn't part of the fixture key, only the bare city name is."""
    monkeypatch.setattr(places_tools, "MOCK_MODE", True)
    for city in ("Denver", "Denver, CO"):
        payload = find_venues.execute(
            {"city": city, "category": "bar", "preferences": []}
        )
        assert venues_of(payload)[0]["matched_by"] == "fixture", city


def test_mock_mode_with_no_recording_is_anhonest_tool_error(monkeypatch) -> None:
    monkeypatch.setattr(places_tools, "MOCK_MODE", True)
    payload = find_venues.execute(
        {"city": "Tokyo", "category": "ramen", "preferences": []}
    )
    assert payload["error"] == "TOOL_ERROR"
    assert "MOCK_MODE" in payload["message"]
    assert "search_ramen" in payload["message"]


def test_mock_mode_digest_skips_the_llm_entirely(monkeypatch, fake_llm, places_data) -> None:
    monkeypatch.setattr(places_tools, "MOCK_MODE", True)
    fake_llm(error=AssertionError("MOCK_MODE must not call the model"))
    payload = digest_reviews.execute({"place_id": places_data.recorded_digest_id})
    assert payload["place_id"] == places_data.recorded_digest_id
    assert payload["pros"]
    assert payload["review_count"] <= 5


def test_mock_mode_replays_the_forecast_on_the_requested_date(monkeypatch) -> None:
    """Recorded hourly times are pinned to capture day; the itinerary
    date moves. MOCK_MODE retimes them so the model never sees a
    forecast for the wrong day."""
    monkeypatch.setattr(weather_tools, "MOCK_MODE", True)
    target = (datetime.now().date() + timedelta(days=3)).isoformat()
    result = get_forecast.execute({"location": "Denver, CO", "date": target})
    assert result["date"] == target
    assert result["hourly"][0]["time"].startswith(target)
    assert len(result["hourly"]) == 24


def test_mock_mode_geocode_failure_is_explicit_not_invented(monkeypatch) -> None:
    monkeypatch.setattr(weather_tools, "MOCK_MODE", True)
    result = get_forecast.execute({"location": "Oslo", "date": future_date()})
    assert result["error"] == "TOOL_ERROR"
    assert "MOCK_MODE" in result["message"]


# -- ToS guard: fixtures ship in the image, so none may hold reviews ---------


def test_no_fixture_stores_raw_review_text() -> None:
    for name in fixture_names():
        data = load_fixture(name)
        assert "reviews" not in data, (
            f"{name}.json stores raw review text — digests only (spec §3.2)"
        )
        assert "review_count" in data or "reviews" not in name


def test_every_places_tool_is_registered() -> None:
    """Seven tools across three specialists, hard cap 11 (spec §9)."""
    from agents.places import PlacesSpecialist

    names = [s["name"] for s in PlacesSpecialist(client=None).registry.schemas()]
    assert names == ["find_venues", "get_venue_details", "digest_reviews"]


# -- budget tools (week 4): pure logic, no HTTP, no fixtures -----------------


def make_venue(
    name: str,
    category: str = "restaurant",
    *,
    price_level: str | None = None,
    lat: float | None = 39.7392,
    lng: float | None = -104.9903,
    place_id: str | None = None,
) -> dict:
    return {
        "place_id": place_id or f"pid_{name}",
        "name": name,
        "category": category,
        "price_level": price_level,
        "latitude": lat,
        "longitude": lng,
    }


def schedule(venues: list[dict], **constraints) -> dict:
    return build_itinerary.execute({"venues": venues, "constraints": constraints})


def check(itinerary: dict, budget: float) -> dict:
    return validate_budget.execute({"itinerary": itinerary, "budget": budget})


# -- travel math (the constants are the walkthrough, spec §3.3) --------------


def test_haversine_zero_for_same_point() -> None:
    from tools.budget_tools import _haversine_km

    assert _haversine_km((39.7, -104.9), (39.7, -104.9)) == 0.0


def test_travel_walks_short_hops_and_drives_long_ones() -> None:
    """~1.1 km straight → 1.45 km road → walk (19 min);
    ~11 km straight → 14.5 km road → drive (29 min)."""
    from tools.budget_tools import _travel_minutes

    assert _travel_minutes((0.0, 0.0), (0.01, 0.0)) == 19   # walk
    assert _travel_minutes((0.0, 0.0), (0.1, 0.0)) == 29    # drive


def test_travel_rounds_up_never_zero_between_places() -> None:
    from tools.budget_tools import _travel_minutes

    # 100 m apart: road130 m → 1.6 min at walking pace → 2 min, not 1 or 0
    assert _travel_minutes((0.0, 0.0), (0.0009, 0.0)) == 2


def test_stop_duration_by_category() -> None:
    from tools.budget_tools import _stop_minutes

    assert _stop_minutes("restaurant") == 75
    assert _stop_minutes("art_museum") == 90   # substring match
    assert _stop_minutes("kite shop") == 60    # unknown → default


# -- build_itinerary ---------------------------------------------------------


def test_itinerary_keeps_input_order_and_pads_travel() -> None:
    itinerary = schedule(
        [
            make_venue("Lunch Spot"),
            make_venue("Denver Art Museum", category="museum",
                       lat=39.7365, lng=-104.9890),
        ],
        date="2026-11-28",
        start="10:00",
        end="17:00",
    )
    assert [s["name"] for s in itinerary["stops"]] == ["Lunch Spot", "Denver Art Museum"]
    assert itinerary["date"] == "2026-11-28"
    first, second = itinerary["stops"]
    assert first["travel_minutes"] == 0            # no origin given
    assert second["travel_minutes"] > 0            # padded from first
    # 10:00 + 75min meal + travel → museum opens its window after lunch
    assert first["start"] == "10:00" and first["end"] == "11:15"
    assert second["start"] > first["end"]          # travel sits between them
    assert itinerary["total_travel_minutes"] == second["travel_minutes"]


def test_itinerary_records_the_no_origin_assumption() -> None:
    itinerary = schedule([make_venue("Lunch Spot")], start="10:00")
    assert any("No starting point" in a for a in itinerary["assumptions"])


def test_itinerary_skips_a_stop_that_would_run_past_end() -> None:
    itinerary = schedule(
        [
            make_venue("Lunch Spot"),                        # 10:00–11:15
            make_venue("Denver Art Museum", category="museum", # +travel +90min
                       lat=39.7365, lng=-104.9890),
        ],
        start="10:00",
        end="11:30",  # museum would finish ~12:45
    )
    assert [s["name"] for s in itinerary["stops"]] == ["Lunch Spot"]
    assert any("Skipped Denver Art Museum" in a for a in itinerary["assumptions"])


def test_itinerary_errors_when_nothing_fits() -> None:
    result = schedule([make_venue("Lunch Spot")], start="10:00", end="10:30")
    assert result["error"] == "TOOL_ERROR"
    assert "nothing fits" in result["message"]


def test_itinerary_rejects_empty_venues() -> None:
    assert schedule([])["error"] == "TOOL_ERROR"


def test_itinerary_rejects_backwards_time_window() -> None:
    result = schedule([make_venue("X")], start="17:00", end="09:00")
    assert result["error"] == "TOOL_ERROR"
    assert "after start" in result["message"]


def test_itinerary_rejects_malformed_times() -> None:
    for bad in ("9am", "25:00", "10:60", None):
        result = schedule([make_venue("X")], start=bad)
        assert result["error"] == "TOOL_ERROR", bad


def test_itinerary_venue_without_name_is_an_error() -> None:
    result = schedule([{"category": "park"}])
    assert result["error"] == "TOOL_ERROR"
    assert "name" in result["message"]


def test_itinerary_missing_coordinates_pads_nothing() -> None:
    itinerary = schedule(
        [
            make_venue("Lunch Spot", lat=None, lng=None),
            make_venue("Museum", category="museum", lat=None, lng=None),
        ],
        start="10:00",
    )
    assert itinerary["total_travel_minutes"] == 0
    assert any("no coordinates" in a for a in itinerary["assumptions"])


def test_itinerary_defaults_run_nine_to_eight() -> None:
    itinerary = schedule([make_venue("Lunch Spot")])
    assert itinerary["start"] == "09:00"
    assert itinerary["stops"][0]["start"] == "09:00"


# -- validate_budget ---------------------------------------------------------


def three_stops() -> dict:
    """$25 lunch + $18 museum (ticket table) + free park = $43."""
    return schedule(
        [
            make_venue("Lunch Spot", price_level="PRICE_LEVEL_MODERATE"),
            make_venue("Denver Art Museum", category="museum"),
            make_venue("City Park", category="park", lat=39.7470, lng=-104.9480),
        ],
        start="10:00",
        end="17:00",
    )


def test_budget_within_budget_has_no_cuts() -> None:
    result = check(three_stops(), 50)
    assert result["within_budget"] is True
    assert result["total"] == 43.0
    assert result["over_under"] == -7.0
    assert result["suggested_cuts"] == []


def test_budget_line_items_show_their_basis() -> None:
    items = {i["name"]: i for i in check(three_stops(), 50)["line_items"]}
    assert items["Lunch Spot"]["cost"] == 25.0
    assert "price_level moderate" in items["Lunch Spot"]["basis"]
    assert items["Lunch Spot"]["estimated"] is False
    assert items["Denver Art Museum"]["cost"] == 18.0   # ticket table wins
    assert "ticket table" in items["Denver Art Museum"]["basis"]
    assert items["City Park"]["cost"] == 0.0
    assert items["City Park"]["basis"] == "park is free"


def test_budget_missing_price_level_is_flagged_as_estimate() -> None:
    itinerary = schedule([make_venue("Mystery Diner")], start="10:00")
    result = check(itinerary, 100)
    item = result["line_items"][0]
    assert item["estimated"] is True
    assert item["cost"] == 25.0            # DEFAULT_TIER_COST
    assert any("no price_level" in a for a in result["assumptions"])


def test_budget_assumptions_always_note_per_person() -> None:
    assert any("per person" in a for a in check(three_stops(), 50)["assumptions"])


def test_budget_over_drops_lowest_priority_first() -> None:
    """Museum ($18) drops before lunch ($25): end of the schedule first."""
    result = check(three_stops(), 40)      # $43 → need to shed $3
    assert result["within_budget"] is False
    assert result["over_under"] == 3.0
    assert len(result["suggested_cuts"]) == 1
    assert result["suggested_cuts"][0].startswith("Drop Denver Art Museum")
    assert "$25 total" in result["suggested_cuts"][0]   # 43 − 18


def test_budget_never_drops_everything() -> None:
    """A one-stop day can't be repaired by dropping: the stop stays and
    the honest over-budget message appears instead."""
    itinerary = schedule(
        [make_venue("Fancy Steakhouse", price_level="PRICE_LEVEL_VERY_EXPENSIVE")],
        start="10:00",
    )
    result = check(itinerary, 30)          # $90 → tier step only reaches $50
    assert [c for c in result["suggested_cuts"] if c.startswith("Drop")] == []
    assert result["suggested_cuts"][-1].startswith("Still")


def test_budget_free_stops_are_never_suggested_as_cuts() -> None:
    """Dropping the free park saves nothing, so it never appears — even
    when the paid stops have to go to fit an absurd budget."""
    result = check(three_stops(), 1)
    assert not any(c.startswith("Drop City Park") for c in result["suggested_cuts"])
    assert any("Drop Lunch Spot" in c for c in result["suggested_cuts"])


def test_budget_tries_a_cheaper_tier_when_dropping_is_not_enough() -> None:
    """Dropping the museum leaves the $90 steakhouse alone — still over,
    so the tier step kicks in and reaches exactly $50."""
    itinerary = schedule(
        [
            make_venue("Fancy Steakhouse", price_level="PRICE_LEVEL_VERY_EXPENSIVE"),
            make_venue("Denver Art Museum", category="museum",
                       lat=39.7365, lng=-104.9890),
        ],
        start="10:00",
        end="17:00",
    )
    result = check(itinerary, 50)          # $108 → drop museum → $90 → tier
    cuts = result["suggested_cuts"]
    assert cuts[0].startswith("Drop Denver Art Museum")
    assert any("Or swap Fancy Steakhouse to expensive" in c for c in cuts)
    assert any("fits the budget" in c for c in cuts)
    assert not cuts[-1].startswith("Still")  # the tier swap did fit


def test_budget_accepts_an_itinerary_object_not_just_dicts() -> None:
    from tools.budget_tools import Itinerary, ItineraryStop

    direct = Itinerary(
        start="10:00",
        end="11:15",
        stops=[ItineraryStop(name="Lunch", category="restaurant",
                             price_level="PRICE_LEVEL_MODERATE",
                             start="10:00", end="11:15", travel_minutes=0)],
        total_travel_minutes=0,
    )
    assert check(direct, 50)["total"] == 25.0


def test_budget_rejects_a_json_string_itinerary() -> None:
    result = validate_budget.execute({"itinerary": '{"stops": []}', "budget": 50})
    assert result["error"] == "TOOL_ERROR"
    assert "structured object" in result["message"]


def test_budget_rejects_a_malformed_itinerary_payload() -> None:
    result = validate_budget.execute({"itinerary": {"stops": "nope"}, "budget": 50})
    assert result["error"] == "TOOL_ERROR"
    assert "Itinerary schema" in result["message"]


def test_budget_rejects_a_non_numeric_budget() -> None:
    result = validate_budget.execute({"itinerary": three_stops(), "budget": "lots"})
    assert result["error"] == "TOOL_ERROR"


def test_budget_tools_expose_structured_schemas() -> None:
    """The LLM sees the object shapes, not JSON strings (spec §3.1)."""
    itinerary_schema = validate_budget.parameters["properties"]["itinerary"]
    assert itinerary_schema["type"] == "object"
    assert "stops" in itinerary_schema["properties"]
    assert validate_budget.parameters["required"] == ["itinerary", "budget"]
    # build_itinerary takes the raw candidates + constraints, both objects.
    assert build_itinerary.parameters["required"] == ["venues", "constraints"]


def test_every_budget_tool_is_registered() -> None:
    """Two of the seven tools; hard cap 11 (spec §9)."""
    from agents.budget import BudgetPlanner

    names = [s["name"] for s in BudgetPlanner(client=None).registry.schemas()]
    assert names == ["build_itinerary", "validate_budget"]
