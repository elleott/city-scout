"""Budget planner tools (spec §3.3) — pure logic, zero API calls.

The most *original* logic in the project, and the most explainable:
  * build_itinerary  — order venues into a timed schedule with travel-time
    padding (haversine × road-factor ÷ mode-speed). No maps/routing API on
    purpose: the heuristic keeps this tool free, deterministic and testable.
  * validate_budget  — itemize estimated costs from Places' price_level
    enum plus a hard-coded adult-ticket table for known attractions, then
    repair an over-budget plan deterministically (drop lowest-priority
    stop, then try a cheaper tier — never an LLM call).

Every tunable is a named constant below — that IS the walkthrough
material (spec §3.3). Costs are per-person estimates; tax and tip are
not modeled (recorded as an assumption instead).
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ValidationError

from tools.registry import ToolError, tool

# -- travel heuristic (spec §3.3: straight-line, deliberately) ---------------
EARTH_RADIUS_KM = 6371.0
ROAD_FACTOR = 1.3          # straight-line km → typical road km
WALK_SPEED_KMH = 4.8       # average city walking pace
DRIVE_SPEED_KMH = 30.0     # stop-and-go city driving
WALK_MAX_KM = 2.0          # road distance at or below this → walk, else drive

# -- how long a stop takes (minutes) -----------------------------------------
STOP_MINUTES = {
    "restaurant": 75,
    "cafe": 45,
    "bar": 60,
    "brewery": 60,
    "museum": 90,
    "park": 60,
}
DEFAULT_STOP_MINUTES = 60
DAY_START_DEFAULT = "09:00"
DAY_END_DEFAULT = "20:00"

# -- cost heuristics ---------------------------------------------------------
# Places' price_level enum → per-person dollars. Used for meals directly and
# as the fallback for anything else (an attraction's price_level, when it
# exists, says nothing about ticket prices — spec §3.2).
TIER_COSTS = {
    "PRICE_LEVEL_INEXPENSIVE": 12.0,
    "PRICE_LEVEL_MODERATE": 25.0,
    "PRICE_LEVEL_EXPENSIVE": 50.0,
    "PRICE_LEVEL_VERY_EXPENSIVE": 90.0,
}
TIER_LADDER = list(TIER_COSTS)  # cheap → expensive, for the repair step
DEFAULT_TIER_COST = TIER_COSTS["PRICE_LEVEL_MODERATE"]

# Hard-coded adult-ticket table for known attractions (substring match on
# "name category", lowercased). Anything not listed falls back to the
# price_level heuristic WITH an explicit estimate flag (spec §3.3).
TICKET_PRICES = {
    "denver art museum": 18.0,
    "denver museum of nature": 19.0,
    "meow wolf": 40.0,
    "elitch gardens": 40.0,
    "downtown aquarium": 25.0,
}

# Categories that cost nothing (a park is free; its food isn't).
FREE_CATEGORIES = ("park", "viewpoint")

# -- structured outputs (spec §1 principle 4) --------------------------------


class ItineraryStop(BaseModel):
    place_id: str | None = None
    name: str
    category: str
    price_level: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    start: str            # city-local "HH:MM"
    end: str              # city-local "HH:MM"
    travel_minutes: int   # padding to REACH this stop (0 for the first)


class Itinerary(BaseModel):
    date: str = ""
    start: str            # requested day start
    end: str              # when the last stop actually finishes
    stops: list[ItineraryStop]
    total_travel_minutes: int
    assumptions: list[str] = []


class LineItem(BaseModel):
    name: str
    cost: float
    basis: str            # where the number came from (walkthrough bait)
    estimated: bool       # true when price_level was missing


class BudgetCheck(BaseModel):
    budget: float
    total: float
    over_under: float     # positive = over budget
    within_budget: bool
    line_items: list[LineItem]
    assumptions: list[str]
    suggested_cuts: list[str] = []


# -- time helpers ------------------------------------------------------------


def _parse_hhmm(value: object, field: str) -> int:
    """\"HH:MM\" → minutes past midnight (ToolError on nonsense)."""
    text = str(value or "").strip()
    parts = text.split(":")
    if len(parts) != 2:
        raise ToolError(f"{field} must be HH:MM, got {value!r}")
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        raise ToolError(f"{field} must be HH:MM, got {value!r}") from None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ToolError(f"{field} out of range: {value!r}")
    return hour * 60 + minute


def _fmt(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# -- travel ------------------------------------------------------------------


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Straight-line distance between (lat, lng) pairs, in km."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def _travel_minutes(a: tuple[float, float], b: tuple[float, float]) -> int:
    """haversine × road-factor ÷ mode-speed, rounded UP (never schedule
    zero travel between two different places). Walk under WALK_MAX_KM."""
    road_km = _haversine_km(a, b) * ROAD_FACTOR
    speed = WALK_SPEED_KMH if road_km <= WALK_MAX_KM else DRIVE_SPEED_KMH
    return math.ceil(road_km / speed * 60)


def _stop_minutes(category: str) -> int:
    """Duration for a category: exact key, else first substring match
    ("art_museum" contains "museum"), else the default."""
    cat = str(category or "").lower()
    if cat in STOP_MINUTES:
        return STOP_MINUTES[cat]
    for key, minutes in STOP_MINUTES.items():
        if key in cat:
            return minutes
    return DEFAULT_STOP_MINUTES


# -- costs -------------------------------------------------------------------


def _cost_for(name: str, category: str, price_level: str | None) -> tuple[float, str, bool]:
    """(dollars, basis, estimated) for one stop. Order matters: the ticket
    table wins over heuristics, free categories win over price_level."""
    text = f"{name} {category}".lower()
    for key, price in TICKET_PRICES.items():
        if key in text:
            return price, f"adult ticket table ({key})", False
    cat = str(category or "").lower()
    if cat in FREE_CATEGORIES:
        return 0.0, f"{cat} is free", False
    if price_level in TIER_COSTS:
        tier = price_level.removeprefix("PRICE_LEVEL_").lower()
        return TIER_COSTS[price_level], f"price_level {tier}", False
    return DEFAULT_TIER_COST, "price_level missing — default estimate", True


def _cheaper_tier(stop: ItineraryStop, cost: float) -> tuple[float, str] | None:
    """One tier down for the most expensive stop, when that's possible."""
    if stop.price_level in TIER_COSTS:
        index = TIER_LADDER.index(stop.price_level)
        if index > 0:
            cheaper = TIER_COSTS[TIER_LADDER[index - 1]]
            if cheaper < cost:
                return cheaper, TIER_LADDER[index - 1].removeprefix("PRICE_LEVEL_").lower()
    for key in TICKET_PRICES:  # ticket-table stop: no tier to
        if key in f"{stop.name} {stop.category}".lower():  # step down — skip
            return None
    cheaper = round(cost * 0.6, 2)  # unknown basis: assume a cheaper option
    if cheaper < cost:
        return cheaper, "cheaper alternative"
    return None


# -- tools (spec §3.3) -------------------------------------------------------


@tool
def build_itinerary(venues: list[dict], constraints: dict) -> Itinerary:
    """Order venues into a timed schedule with travel-time padding.

    venues: candidates from find_venues (place_id, name, category,
      latitude/longitude when known, price_level).
    constraints: {"date": "YYYY-MM-DD", "start": "HH:MM", "end": "HH:MM"}
      — all optional (defaults: day start 09:00, end 20:00).

    Deterministic: venues keep the order they were given (Places already
    ranked them), each stop gets ceil(haversine × road-factor ÷ speed)
    minutes of travel, and a stop that would run past `end` is dropped
    with an assumption instead of silently squeezed."""
    if not isinstance(venues, (list, tuple)):
        raise ToolError(f"venues must be a list, got {type(venues).__name__}")
    if not venues:
        raise ToolError("no venues to schedule — call find_venues first")
    if constraints is None:
        constraints = {}
    if not isinstance(constraints, dict):
        raise ToolError(f"constraints must be a dict, got {type(constraints).__name__}")

    day_start = _parse_hhmm(constraints.get("start", DAY_START_DEFAULT), "start")
    day_end = _parse_hhmm(constraints.get("end", DAY_END_DEFAULT), "end")
    if day_end <= day_start:
        raise ToolError(f"end ({_fmt(day_end)}) must be after start ({_fmt(day_start)})")
    date = str(constraints.get("date") or "")

    cursor = day_start
    previous: tuple[float, float] | None = None
    stops: list[ItineraryStop] = []
    assumptions: list[str] = []
    total_travel = 0

    for index, venue in enumerate(venues):
        if not isinstance(venue, dict) or not str(venue.get("name") or "").strip():
            raise ToolError(f"venues[{index}] must be a dict with a name")
        name = str(venue["name"]).strip()
        category = str(venue.get("category") or "venue")
        latitude = venue.get("latitude")
        longitude = venue.get("longitude")
        has_coords = isinstance(latitude, (int, float)) and isinstance(longitude, (int, float))

        if not stops:
            travel = 0  # no origin given: the day starts at `start`
            assumptions.append(
                f"No starting point given — the first stop begins at {_fmt(day_start)}"
            )
        elif not has_coords:
            travel = 0
            assumptions.append(f"{name}: no coordinates — travel time not padded")
        elif previous is None:
            travel = 0
            assumptions.append(
                f"{name}: previous stop's coordinates unknown — travel not padded"
            )
        else:
            travel = _travel_minutes(previous, (float(latitude), float(longitude)))

        begin = cursor + travel
        finish = begin + _stop_minutes(category)
        if finish > day_end:
            assumptions.append(
                f"Skipped {name}: {_fmt(begin)}–{_fmt(finish)} would run past {_fmt(day_end)}"
            )
            continue

        stops.append(
            ItineraryStop(
                place_id=str(venue.get("place_id") or "") or None,
                name=name,
                category=category,
                price_level=venue.get("price_level"),
                latitude=float(latitude) if has_coords else None,
                longitude=float(longitude) if has_coords else None,
                start=_fmt(begin),
                end=_fmt(finish),
                travel_minutes=travel,
            )
        )
        total_travel += travel
        cursor = finish
        previous = (float(latitude), float(longitude)) if has_coords else previous

    if not stops:
        raise ToolError(
            f"nothing fits before {_fmt(day_end)} — widen the time window "
            "or schedule fewer stops"
        )
    return Itinerary(
        date=date,
        start=_fmt(day_start),
        end=_fmt(cursor),
        stops=stops,
        total_travel_minutes=total_travel,
        assumptions=assumptions,
    )


@tool
def validate_budget(itinerary: Itinerary, budget: float) -> BudgetCheck:
    """Itemize estimated costs for an itinerary against `budget` (total,
    not per-person). Returns over/under, a line item per stop with its
    `basis` (ticket table / price_level / estimate), assumptions, and —
    when over budget — deterministic suggested cuts: drop lowest-priority
    stops first, then try a cheaper tier on the priciest remaining stop.

    Pass `itinerary` as the structured object build_itinerary returned —
    NOT a JSON string."""
    if isinstance(itinerary, str):
        raise ToolError(
            "itinerary must be the structured object build_itinerary "
            "returned, not a JSON string"
        )
    if isinstance(itinerary, dict):
        try:
            itinerary = Itinerary.model_validate(itinerary)
        except ValidationError:
            raise ToolError(
                "itinerary payload does not match the Itinerary schema "
                "(did you pass build_itinerary's output through unchanged?)"
            ) from None
    try:
        budget = float(budget)
    except (TypeError, ValueError):
        raise ToolError(f"budget must be a number, got {budget!r}") from None

    costs: list[float] = []
    line_items: list[LineItem] = []
    assumptions: list[str] = ["Estimates are per person; tax and tip not included"]
    for stop in itinerary.stops:
        cost, basis, estimated = _cost_for(stop.name, stop.category, stop.price_level)
        costs.append(cost)
        line_items.append(
            LineItem(name=stop.name, cost=cost, basis=basis, estimated=estimated)
        )
        if estimated:
            assumptions.append(
                f"{stop.name}: no price_level — assumed ${cost:g} (estimate)"
            )
    assumptions.extend(itinerary.assumptions)

    total = round(sum(costs), 2)
    over_under = round(total - budget, 2)
    suggested_cuts: list[str] = []

    if over_under > 0:
        # Step 1: drop stops from the END of the schedule (lowest priority
        # first), running totals after each drop — but never the last stop:
        # an itinerary with nothing in it repairs nothing.
        running = total
        kept = list(range(len(itinerary.stops)))
        for index in reversed(list(kept)):
            if running <= budget or len(kept) <= 1:
                break
            if costs[index] <= 0:
                continue  # dropping a free stop saves nothing
            running = round(running - costs[index], 2)
            kept.remove(index)
            suggested_cuts.append(
                f"Drop {itinerary.stops[index].name} (est. ${costs[index]:g}) "
                f"→ ${running:g} total"
            )

        # Step 2: try a cheaper tier on the priciest stop that remains.
        fits = running <= budget
        if not fits and kept:
            priciest = max(kept, key=lambda i: costs[i])
            deal = _cheaper_tier(itinerary.stops[priciest], costs[priciest])
            if deal is not None:
                cheaper, tier = deal
                alt = round(running - (costs[priciest] - cheaper), 2)
                fits = alt <= budget
                suffix = " — fits the budget" if fits else ""
                suggested_cuts.append(
                    f"Or swap {itinerary.stops[priciest].name} to {tier} "
                    f"(est. ${cheaper:g}) → ${alt:g} total{suffix}"
                )
        if not fits:
            suggested_cuts.append(
                f"Still ${round(running - budget, 2):g} over even after those "
                "cuts — raise the budget or plan a shorter day"
            )

    return BudgetCheck(
        budget=budget,
        total=total,
        over_under=over_under,
        within_budget=over_under <= 0,
        line_items=line_items,
        assumptions=assumptions,
        suggested_cuts=suggested_cuts,
    )
