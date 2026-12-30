"""Weather tools (spec §3.1): geocoding + forecast + feasibility.

Two registered tools — everything else in this module is support code:

  * get_forecast(location, date)          → ForecastResult (structured)
  * classify_activity_feasibility(...)    → Feasibility   (structured)

Design decisions worth defending in the walkthrough:

  * Geocoding lives INSIDE get_forecast (no extra tool slot, spec §3.1).
  * Ambiguity is a ToolError whose message lists candidates, so the
    coordinator can relay a clarifying question instead of guessing.
  * Bare "Portland" (several equally-sized cities) is ambiguous; bare
    "Denver" resolves to Colorado via an explicit population-dominance
    constant — the flagship demo query stays frictionless while the
    spec's Portland edge case still triggers.
  * All thresholds are named constants at the top of the file: the
    feasibility rules are explainable and unit-testable by design.
  * _get_json is the module's ONE HTTP seam — tests monkeypatch it, and
    MOCK_MODE=1 replays a recorded fixture from fixtures/ right at the
    top (the same files, so a recording is never test-only).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field, ValidationError

from fixtures import load_first, load_prefix
from settings import MOCK_MODE
from tools.registry import ToolError, tool

# -- constants (spec §3.1: thresholds are explicit, not magic numbers) ------

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HTTP_TIMEOUT = 5.0

FORECAST_HORIZON_DAYS = 16  # Open-Meteo forecasts ~16 days out
MAX_CANDIDATES_SHOWN = 5    # candidates listed in an ambiguity error
DOMINANCE_RATIO = 50        # top city's population must beat #2 by this
                            # factor before a bare name resolves on its own
                            # (Denver 729k vs 3.8k → resolves; Portland
                            # 652k vs 67k → ambiguous, spec §3.1)

# Feasibility evaluation window: itinerary activities happen in the day,
# so night-time cold/rain never vetoes a daytime plan.
DAYTIME_START_HOUR = 9      # city-local, inclusive
DAYTIME_END_HOUR = 18       # city-local, inclusive
MAX_UNFAVORABLE_HOURS = 3   # of the ~10 daytime hours, before "infeasible"


@dataclass(frozen=True)
class Thresholds:
    """Per-activity-class limits. Violating ANY field is a breach."""

    min_temp_c: float
    max_temp_c: float
    max_precip_probability: float  # %
    max_wind_kmh: float


THRESHOLDS: dict[str, Thresholds] = {
    "outdoor": Thresholds(
        min_temp_c=5.0, max_temp_c=33.0, max_precip_probability=40.0, max_wind_kmh=45.0
    ),
    "hiking": Thresholds(
        min_temp_c=2.0, max_temp_c=28.0, max_precip_probability=30.0, max_wind_kmh=40.0
    ),
    "beach": Thresholds(
        min_temp_c=22.0, max_temp_c=40.0, max_precip_probability=20.0, max_wind_kmh=35.0
    ),
}

INDOOR_KEYWORDS = (
    "museum", "gallery", "indoor", "cinema", "theater", "theatre",
    "library", "shopping", "mall", "bowling", "restaurant", "cafe",
)
HIKING_KEYWORDS = ("hiking", "trail", "trek", "mountain", "backpack")
BEACH_KEYWORDS = ("beach", "swim", "surf", "sunbath")


# -- structured outputs (spec §1 principle 4) --------------------------------


class HourlyCondition(BaseModel):
    time: str                        # city-local ISO hour, e.g. "2026-11-21T15:00"
    temperature_c: float
    precipitation_probability: float | None  # %; None = not reported
    precipitation_mm: float
    wind_kmh: float
    weather_code: int                # WMO code, as the API returns it


class ForecastResult(BaseModel):
    location: str        # what the user asked for, e.g. "Denver, CO"
    resolved: str        # "Denver, Colorado, United States"
    latitude: float
    longitude: float
    timezone: str        # IANA, from the API — "afternoon" means THIS zone
    date: str            # ISO date the forecast targets
    hourly: list[HourlyCondition]


class Feasibility(BaseModel):
    feasible: bool
    reason: str
    # Hour starts (city-local "HH:MM") that passed/failed the thresholds.
    # The coordinator uses a contiguous feasible run to relocate an outdoor
    # stop before giving up and swapping it for an indoor venue (§10.1 #6).
    feasible_hours: list[str] = Field(default_factory=list)
    infeasible_hours: list[str] = Field(default_factory=list)


# -- the one HTTP seam (tests monkeypatch this; MOCK_MODE hooks in week 3) ---


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _retime(data: dict, date: str) -> dict:
    """MOCK_MODE only: rewrite recorded hourly timestamps onto `date`.

    A recorded forecast is pinned to the day it was captured, but the
    itinerary date moves — and `get_forecast` validates `date` against
    today before we ever get here. Replaying the recording verbatim would
    hand the model a forecast for the wrong day, so we shift the date
    part of each hourly timestamp and leave the values alone."""
    hourly = data.get("hourly")
    if not isinstance(hourly, dict):
        return data
    times = hourly.get("time")
    if not isinstance(times, list):
        return data
    hourly["time"] = [
        f"{date}{str(t)[10:]}" if isinstance(t, str) and len(t) >= 10 else t
        for t in times
    ]
    return data


def _mock_response(url: str, params: dict) -> dict:
    """Replay a recorded Open-Meteo response (MOCK_MODE=1), else ToolError."""
    if "geocoding" in url:
        # No catch-all: replaying Denver's geocoder for an unrecorded city
        # would invent a resolution. An honest ToolError beats a wrong one.
        found = load_first(f"geocode_{_slug(params.get('name') or '')}")
        if found is not None:
            return found
    elif "forecast" in url:
        start = str(params.get("start_date") or "")
        found = load_first(f"forecast_{start}", "forecast_default") or load_prefix("forecast_")
        if found is not None:
            return _retime(found, start) if start else found
    raise ToolError(
        f"MOCK_MODE=1 has no recording for {url} ({params}) — set MOCK_MODE=0 for a live call"
    )


def _get_json(url: str, params: dict) -> dict:
    """GET url, return parsed JSON. NEVER raises anything but ToolError."""
    if MOCK_MODE:
        return _mock_response(url, params)
    try:
        response = httpx.get(url, params=params, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise ToolError(f"weather API returned HTTP {status} for {url}") from None
    except httpx.HTTPError as exc:
        raise ToolError(f"weather API unreachable ({type(exc).__name__}: {exc})") from None
    except ValueError as exc:
        raise ToolError(f"weather API returned invalid JSON: {exc}") from None


# -- geocoding (internal helper, NOT a tool) --------------------------------


def _label(candidate: dict) -> str:
    # admin2 (county) is dropped: "Denver, Colorado, Denver, United States"
    # reads worse than "Denver, Colorado, United States" and admin1+country
    # is what disambiguates for the user.
    parts = [
        str(candidate.get(key) or "")
        for key in ("name", "admin1", "country")
    ]
    return ", ".join(p for p in parts if p)


def _candidates(results: list[dict]) -> str:
    labels = [_label(r) for r in results[:MAX_CANDIDATES_SHOWN]]
    extra = len(results) - len(labels)
    return " | ".join(labels) + (f" (+{extra} more)" if extra else "")


def _matches_qualifier(candidate: dict, qualifier: str) -> bool:
    """Word-prefix match: "CO" → Colorado, "OR" → Oregon, "US" → US.

    Heuristic by design — state abbreviations are prefixes of the state
    name in the common case. Deliberately matches ONLY name/admin1/
    country: admin2 words like "Lincoln County" would swallow "CO".
    When the heuristic misses ("NY" vs "New York") the caller reports
    candidates instead of guessing, which is the spec's contract."""
    words = " ".join(
        str(candidate.get(key) or "")
        for key in ("name", "admin1", "country", "country_code")
    ).lower().split()
    needle = qualifier.lower()
    return any(word.startswith(needle) for word in words)


def _geocode(location: str) -> dict:
    """Resolve a location string to one geocoding candidate.

    Raises ToolError listing candidates when the name is ambiguous, so
    the coordinator can ask the user which one they meant (spec §3.1)."""
    name, _, qualifier = location.partition(",")
    name, qualifier = name.strip(), qualifier.strip()
    if not name:
        raise ToolError(f"empty location in {location!r}")

    data = _get_json(
        GEOCODING_URL,
        {"name": name, "count": 10, "language": "en", "format": "json"},
    )
    results = [
        r for r in data.get("results") or []
        if str(r.get("name") or "").lower() == name.lower()
    ]
    if not results:
        raise ToolError(
            f"unknown location {location!r}: no place named {name!r} found"
        )

    if qualifier:
        matched = [r for r in results if _matches_qualifier(r, qualifier)]
        if not matched:
            raise ToolError(
                f"unknown location {location!r}: {qualifier!r} matches none of: "
                f"{_candidates(results)}"
            )
        results = matched
    if len(results) == 1:
        return results[0]

    if not qualifier:
        # Bare name, several matches: only a dominant population resolves
        # it silently (Denver, CO); otherwise fall through to ambiguity.
        ranked = sorted(results, key=lambda r: r.get("population") or 0, reverse=True)
        top, runner_up = ranked[0], ranked[1]
        top_population = top.get("population") or 0
        if top_population >= DOMINANCE_RATIO * (runner_up.get("population") or 0):
            return top
        results = ranked

    raise ToolError(
        f"ambiguous location {location!r}: candidates: {_candidates(results)}. "
        "Ask the user which one they mean."
    )


# -- tools (spec §3.1) -------------------------------------------------------


@tool
def get_forecast(location: str, date: str) -> ForecastResult:
    """Resolve location via Open-Meteo geocoding, then return hourly
    conditions for the target date, including the resolved IANA timezone.
    Raises TOOL_ERROR on: unknown location, ambiguous city name
    (error message lists candidates so the coordinator can ask the user),
    past dates, or dates beyond the ~16-day forecast horizon."""
    candidate = _geocode(location)

    try:
        target = datetime.strptime(date.strip(), "%Y-%m-%d").date()
    except (ValueError, AttributeError):
        raise ToolError(
            f"invalid date {date!r}: expected ISO format YYYY-MM-DD"
        ) from None

    timezone = str(candidate.get("timezone") or "UTC")
    try:
        city_today = datetime.now(ZoneInfo(timezone)).date()
    except (ValueError, KeyError):  # unknown/unusable IANA key from geocoding
        raise ToolError(f"geocoding returned an unusable timezone: {timezone!r}") from None
    if target < city_today:
        raise ToolError(
            f"date {target.isoformat()} is in the past in "
            f"{_label(candidate)} (today is {city_today.isoformat()})"
        )
    if target > city_today + timedelta(days=FORECAST_HORIZON_DAYS):
        raise ToolError(
            f"date {target.isoformat()} is beyond the {FORECAST_HORIZON_DAYS}-day "
            f"forecast horizon (latest: "
            f"{(city_today + timedelta(days=FORECAST_HORIZON_DAYS)).isoformat()})"
        )

    data = _get_json(
        FORECAST_URL,
        {
            "latitude": candidate["latitude"],
            "longitude": candidate["longitude"],
            "hourly": (
                "temperature_2m,precipitation_probability,precipitation,"
                "wind_speed_10m,weather_code"
            ),
            "start_date": target.isoformat(),
            "end_date": target.isoformat(),
            "timezone": "auto",  # city-local hours + IANA tz back from the API
        },
    )
    if data.get("error"):
        raise ToolError(f"forecast API rejected the request: {data.get('reason')}")
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise ToolError(
            f"forecast API returned no hourly data for "
            f"{_label(candidate)} on {target.isoformat()}"
        )

    def column(key: str, default: float) -> list:
        values = hourly.get(key) or []
        return [values[i] if i < len(values) and values[i] is not None else default
                for i in range(len(times))]

    temperatures = column("temperature_2m", 0.0)
    probabilities = hourly.get("precipitation_probability") or []
    precipitation = column("precipitation", 0.0)
    winds = column("wind_speed_10m", 0.0)
    codes = column("weather_code", 0)

    conditions = [
        HourlyCondition(
            time=times[i],
            temperature_c=temperatures[i],
            precipitation_probability=(
                probabilities[i] if i < len(probabilities) else None
            ),
            precipitation_mm=precipitation[i],
            wind_kmh=winds[i],
            weather_code=int(codes[i]),
        )
        for i in range(len(times))
    ]
    return ForecastResult(
        location=location,
        resolved=_label(candidate),
        latitude=float(data.get("latitude") or candidate["latitude"]),
        longitude=float(data.get("longitude") or candidate["longitude"]),
        timezone=timezone,
        date=target.isoformat(),
        hourly=conditions,
    )


def _classify_activity(activity: str) -> str:
    """Map a free-text activity to a threshold class (explicit keywords)."""
    text = activity.lower()
    if any(word in text for word in INDOOR_KEYWORDS):
        return "indoor"
    if any(word in text for word in HIKING_KEYWORDS):
        return "hiking"
    if any(word in text for word in BEACH_KEYWORDS):
        return "beach"
    return "outdoor"


def _hour_of(condition: HourlyCondition) -> int:
    try:
        return int(condition.time[11:13])
    except (ValueError, IndexError):
        return DAYTIME_START_HOUR  # malformed timestamp: treat as daytime


def _breaches(condition: HourlyCondition, limits: Thresholds) -> list[str]:
    """Which threshold fields this hour violates (empty list = ok)."""
    problems = []
    if condition.temperature_c < limits.min_temp_c:
        problems.append(
            f"{condition.temperature_c:g}°C < min {limits.min_temp_c:g}°C"
        )
    if condition.temperature_c > limits.max_temp_c:
        problems.append(
            f"{condition.temperature_c:g}°C > max {limits.max_temp_c:g}°C"
        )
    probability = condition.precipitation_probability
    if probability is not None and probability > limits.max_precip_probability:
        problems.append(
            f"{probability:g}% rain > max {limits.max_precip_probability:g}%"
        )
    if condition.wind_kmh > limits.max_wind_kmh:
        problems.append(
            f"wind {condition.wind_kmh:g} km/h > max {limits.max_wind_kmh:g} km/h"
        )
    return problems


@tool
def classify_activity_feasibility(forecast: ForecastResult, activity: str) -> Feasibility:
    """Rule-based: given forecast + activity, return
    {feasible: bool, reason: str}. Thresholds for temp/precip/wind
    per activity type are explicit constants (great walkthrough material).
    Pass `forecast` as the structured object get_forecast returned —
    NOT a JSON string."""
    if isinstance(forecast, str):
        raise ToolError(
            "forecast must be the structured object get_forecast returned, "
            "not a JSON string"
        )
    if isinstance(forecast, dict):
        try:
            forecast = ForecastResult.model_validate(forecast)
        except ValidationError:
            raise ToolError(
                "forecast payload does not match the ForecastResult schema "
                "(did you pass get_forecast's output through unchanged?)"
            ) from None

    activity_class = _classify_activity(activity)
    daytime = [
        h for h in forecast.hourly
        if DAYTIME_START_HOUR <= _hour_of(h) <= DAYTIME_END_HOUR
    ] or forecast.hourly  # partial-day forecast: evaluate what we have
    if not daytime:
        raise ToolError("forecast has no hourly data to classify")

    if activity_class == "indoor":
        return Feasibility(
            feasible=True,
            reason=f"{activity!r} is indoor — outdoor conditions don't affect it",
            feasible_hours=[h.time[11:16] for h in daytime],
        )

    limits = THRESHOLDS[activity_class]
    bad = [
        (h, problems)
        for h in daytime
        if (problems := _breaches(h, limits))
    ]
    feasible = len(bad) <= MAX_UNFAVORABLE_HOURS
    detail = "; ".join(
        f"{h.time[11:16]}: {', '.join(problems)}" for h, problems in bad[:3]
    )
    if len(bad) > 3:
        detail += f"; …{len(bad) - 3} more hour(s)"
    if feasible:
        reason = (
            f"{activity_class} feasible: {len(daytime) - len(bad)}/{len(daytime)} "
            f"daytime hours within {activity_class} thresholds"
            + (f" (worst: {detail})" if detail else "")
        )
    else:
        reason = (
            f"{activity_class} infeasible: {len(bad)} of {len(daytime)} daytime "
            f"hours breach {activity_class} thresholds — {detail}"
        )
    return Feasibility(
        feasible=feasible,
        reason=reason,
        feasible_hours=[
            h.time[11:16] for h in daytime if not _breaches(h, limits)
        ],
        infeasible_hours=[h.time[11:16] for h, _ in bad],
    )
