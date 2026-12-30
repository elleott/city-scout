"""Coordinator (spec §4.2, week 4) — explicit orchestration, not another
LLM loop. The two LLM round-trips are parse (user text → PlanRequest) and
synthesize (structured results → prose); everything between them is
plain Python, which is what makes the flow testable with a scripted fake
client (spec §7: assert on structure, not prose).

Message flow (spec §1 diagram):
    parse → weather ∥ places → reconcile (one indoor re-dispatch) →
    budget → synthesize.

Specialists never see each other's output (spec §1 principle 2); all
results meet here. A specialist that fails or times out degrades its
section instead of killing the request (spec §1 principle 3).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import date as Date
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from agents.base import function_declaration, generate_with_backoff, load_prompt
from agents.budget import BudgetPlanner
from agents.places import PlacesSpecialist
from agents.weather import WeatherSpecialist
from settings import GEMINI_API_KEY, GEMINI_MODEL
from tools.registry import tool

log = logging.getLogger(__name__)

# A specialist runs its own LLM loop (several round-trips + tools). Cloud
# Run's --timeout 300 bounds the whole request; these bound each seat.
SPECIALIST_TIMEOUT = 60.0
SYNTHESIS_TIMEOUT = 30.0
MIN_RELOCATION_HOURS = 2  # a contiguous good window long enough for a stop
# Chat history is client-supplied (no server-side conversation state). Bound
# both the number of turns and each turn's size so a long chat can't bloat
# the parse prompt — spec §10.1 session 2.
MAX_HISTORY_MESSAGES = 6  # three user/assistant exchanges
MAX_HISTORY_CHARS = 1200
OUTDOOR_HINTS = ("park", "outdoor", "hiking", "trail", "beach", "garden", "zoo")
INDOOR_HINTS = ("museum", "gallery", "indoor", "cinema", "theater", "library", "mall")

# Progress hooks are explicit callbacks, never global state (spec §10.1 #3).
# The sink decides how to deliver them (SSE queue in main.py, list in tests).
EventSink = Callable[[str, dict[str, Any]], None]


def _emit(on_event: EventSink | None, event: str, data: dict[str, Any]) -> None:
    """Fire an event; a broken or disconnected sink never kills planning."""
    if on_event is None:
        return
    try:
        on_event(event, data)
    except Exception as exc:  # noqa: BLE001 - delivery is best effort
        log.warning("event sink failed (%s)", exc)


# -- structured outputs (spec §1 principle 4) --------------------------------


class PlanRequest(BaseModel):
    """What parse must extract before any specialist runs (spec §4.2)."""

    city: str
    date: Date | None = None       # default: today (injected at parse time)
    timezone: str | None = None    # IANA, filled from the weather result
    budget: float | None = None
    dietary: list[str] = []
    activity_preferences: list[str] = []
    indoor_if_rain: bool = True


@tool
def submit_plan(
    city: str,
    date: str | None = None,
    budget: float | None = None,
    dietary: list[str] | None = None,
    activity_preferences: list[str] | None = None,
    indoor_if_rain: bool = True,
) -> dict:
    """Submit the parsed plan request once the city (and any explicit
    constraints) are known. Call this instead of answering in prose."""
    return {
        "city": city,
        "date": date,
        "budget": budget,
        "dietary": dietary or [],
        "activity_preferences": activity_preferences or [],
        "indoor_if_rain": indoor_if_rain,
    }


class ChatSections(BaseModel):
    """The structured seam beside `reply` (spec §10.1 session 1).

    These are the coordinator's validated results — the UI (and later map
    pins / SSE chips) consume them instead of parsing prose. Empty sections
    mean "not reached": a clarifying question short-circuits before any
    specialist runs, and a failed section degrades to empty data, not an
    exception.
    """

    plan: dict[str, Any] | None = None
    weather: dict[str, Any] | None = None
    venues: list[dict[str, Any]] = Field(default_factory=list)
    itinerary: list[dict[str, Any]] = Field(default_factory=list)
    budget_check: dict[str, Any] | None = None
    reconciliation: str | None = None


class ChatResult(BaseModel):
    """Coordinator output: prose plus its structured backing (spec §7)."""

    reply: str
    structured: ChatSections | None = None


# -- tolerant structured-result parsing (specialists promise JSON) -----------


def _extract_json(text: Any) -> dict | None:
    """Pull a JSON object out of a specialist reply.

    Prompts demand bare JSON, but models occasionally wrap it in ```json
    fences or add a sentence — be liberal in what we accept, then validate
    the shape we actually use. Returns None for prose/unparseable output.
    """
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        cleaned = cleaned.removesuffix("```").strip()
    try:
        value = json.loads(cleaned)
    except (ValueError, TypeError):
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start : end + 1])
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _venues(result: dict | None) -> list[dict]:
    """Venue dicts from a places result, normalized for budget_tools."""
    if not result:
        return []
    raw = result.get("venues") or []
    if not isinstance(raw, list):
        return []
    venues = []
    for venue in raw:
        if not isinstance(venue, dict) or not str(venue.get("name") or "").strip():
            continue
        venues.append(
            {
                "place_id": str(venue.get("place_id") or "") or None,
                "name": str(venue["name"]).strip(),
                "category": str(venue.get("category") or ""),
                "price_level": venue.get("price_level"),
                "latitude": venue.get("latitude"),
                "longitude": venue.get("longitude"),
                "rating": venue.get("rating"),
                "matched_by": venue.get("matched_by", "none"),
            }
        )
    return venues


def _outdoor(venues: list[dict]) -> bool:
    """Deterministic venue-based half of the reconciliation trigger.

    The other half is `indoor_if_rain`; either one plus an infeasible
    outdoor forecast fires the single re-dispatch (spec §8 notes)."""
    for venue in venues:
        text = f"{venue.get('category') or ''} {venue.get('name') or ''}".lower()
        if any(word in text for word in OUTDOOR_HINTS):
            return True
    return False


def _feasible_window(feasibility: dict[str, Any]) -> dict[str, str] | None:
    """Longest contiguous run of feasible hour starts, as {start, end}.

    `end` is the hour after the last good one, so a one-hour stop scheduled
    at the last good hour still fits. A missing/short window means relocation
    isn't worth trying and the indoor swap path stays in charge (§10.1 #6).
    """
    raw = feasibility.get("feasible_hours")
    if not isinstance(raw, list):
        return None
    hours: set[int] = set()
    for value in raw:
        if isinstance(value, str) and len(value) >= 2:
            try:
                hours.add(int(value[:2]))
            except ValueError:
                continue
    best: list[int] = []
    run: list[int] = []
    for hour in sorted(hours):
        run = run + [hour] if run and hour == run[-1] + 1 else [hour]
        if len(run) > len(best):
            best = list(run)
    if len(best) < MIN_RELOCATION_HOURS:
        return None
    return {"start": f"{best[0]:02d}:00", "end": f"{best[-1] + 1:02d}:00"}


# -- deterministic task construction (no LLM in the control flow) ------------


def _weather_task(plan: PlanRequest) -> str:
    target = plan.date.isoformat() if plan.date else "today"
    return (
        f"City: {plan.city}. Date: {target}. "
        "Activity: outdoor sightseeing walking. Return the JSON object your "
        "prompt specifies, including feasibility for that activity."
    )


def _places_task(plan: PlanRequest, *, indoor: bool = False) -> str:
    if plan.dietary:
        category = "restaurant"
    elif plan.activity_preferences:
        category = str(plan.activity_preferences[0])
    else:
        category = "attraction"
    preferences = list(plan.dietary) + list(plan.activity_preferences)
    if indoor:
        # Places has no `indoor` filter — a preference word is all we have
        # (spec §3.2: keyword heuristic, never overclaim the match).
        preferences.append("indoor")
    target = plan.date.isoformat() if plan.date else "today"
    hint = (
        " The weather makes outdoor options infeasible: prefer indoor venues "
        "(museums, galleries, cafes) and say so in your summary."
        if indoor
        else ""
    )
    return (
        f"City: {plan.city}. Date: {target}. Category: {category}. "
        f"Preferences: {preferences}. Return the JSON object your prompt "
        f"specifies.{hint}"
    )


def _budget_task(plan: PlanRequest, venues: list[dict]) -> str:
    constraints: dict[str, Any] = {}
    if plan.date:
        constraints["date"] = plan.date.isoformat()
    constraints.update(start="09:00", end="20:00")
    if plan.budget is None:
        instruction = "No budget was given: call build_itinerary only; skip validate_budget."
    else:
        instruction = (
            f"Budget: ${plan.budget:g} total. Call build_itinerary, then "
            "validate_budget on the itinerary it returned."
        )
    return (
        f"Schedule these venues: {json.dumps(venues, ensure_ascii=False)}\n"
        f"Constraints: {json.dumps(constraints)}\n{instruction}\n"
        "Return the JSON object your prompt specifies."
    )


# -- parse input: bounded conversation replay (spec §10.1 session 2) ---------


def _parse_contents(
    message: str,
    history: list[dict[str, str]] | None = None,
    plan: dict[str, Any] | None = None,
) -> list[types.Content]:
    """Turn the client's history plus the new message into Gemini contents.

    Only the parse round sees history — specialists get self-contained tasks
    and never see each other's output (spec §1 principle 2). The client
    echoes back the previous structured plan, so a refinement like "make
    dinner cheaper" carries the old city/date/dietary constraints without
    the server remembering anything. Both the turn count and per-turn size
    are bounded; malformed or empty entries are skipped.
    """
    contents: list[types.Content] = []
    for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("content") or "").strip()
        if not text:
            continue
        role = "user" if item.get("role") == "user" else "model"
        contents.append(
            types.Content(role=role, parts=[types.Part(text=text[:MAX_HISTORY_CHARS])])
        )
    if isinstance(plan, dict) and plan:
        line = "Prior plan (JSON): " + json.dumps(plan, ensure_ascii=False, default=str)
        line = line[:MAX_HISTORY_CHARS]
        if contents and contents[-1].role == "model":
            contents[-1].parts.append(types.Part(text="\n" + line))
        else:
            contents.append(types.Content(role="model", parts=[types.Part(text=line)]))
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
    return contents


# -- coordinator -------------------------------------------------------------


class Coordinator:
    def __init__(
        self,
        *,
        weather: Any = None,
        places: Any = None,
        budget: Any = None,
        client: Any = None,
    ) -> None:
        self.weather = weather or WeatherSpecialist()
        self.places = places or PlacesSpecialist()
        self.budget = budget or BudgetPlanner()
        self.client = client or genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_MODEL
        self.system_prompt = load_prompt("coordinator")

    # -- LLM seams -----------------------------------------------------------

    async def _parse(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        prior_plan: dict[str, Any] | None = None,
        on_event: EventSink | None = None,
    ) -> tuple[PlanRequest | None, str | None]:
        """LLM round 1: user text (+ bounded prior turns) → PlanRequest.

        Returns (plan, None) on success, or (None, question) when the user
        must be asked for a missing field (spec §4.2 step 1)."""
        _emit(on_event, "progress", {"step": "parse", "status": "running",
                                     "message": "Understanding your request…"})
        config = types.GenerateContentConfig(
            system_instruction=(
                f"{self.system_prompt}\n\nToday's date is {Date.today().isoformat()}."
            ),
            tools=[types.Tool(function_declarations=[function_declaration(submit_plan.schema())])],
        )
        response = await generate_with_backoff(
            self.client,
            model=self.model,
            contents=_parse_contents(message, history, prior_plan),
            config=config,
        )
        calls = response.function_calls or []
        call = next((c for c in calls if c.name == "submit_plan"), None)
        if call is not None:
            try:
                args = dict(call.args or {})
                raw = submit_plan.fn(**args)
                if not str(raw.get("city") or "").strip():
                    raise ValueError("city is required")
                parsed_date = None
                if raw.get("date"):
                    parsed_date = Date.fromisoformat(str(raw["date"]))
                plan = PlanRequest(
                    city=str(raw["city"]).strip(),
                    date=parsed_date,
                    budget=float(raw["budget"]) if raw.get("budget") is not None else None,
                    dietary=[str(d) for d in raw.get("dietary") or []],
                    activity_preferences=[str(a) for a in raw.get("activity_preferences") or []],
                    indoor_if_rain=bool(raw.get("indoor_if_rain", True)),
                )
                _emit(on_event, "progress", {"step": "parse", "status": "ok",
                                             "message": f"Planning in {plan.city}."})
                return plan, None
            except (TypeError, ValueError, ValidationError) as exc:
                log.warning("parse produced invalid args (%s); asking the user", exc)
        # No function call (or a bad one): relay the model's own clarifying
        # question when it produced one, else use a deterministic fallback.
        text = (getattr(response, "text", None) or "").strip()
        question = text if text and "?" in text else (
            "Which city should I plan for, and on what date? (A budget and any "
            "dietary or indoor preferences help too.)"
        )
        return None, question

    async def _seat(
        self, agent: Any, task: str, on_event: EventSink | None = None
    ) -> dict | None:
        """Run one specialist with a timeout; turn failure into data."""
        name = getattr(agent, "name", type(agent).__name__)
        _emit(on_event, "progress", {"step": name, "status": "running",
                                     "message": f"Checking {name}…"})
        try:
            reply = await asyncio.wait_for(agent.run(task), timeout=SPECIALIST_TIMEOUT)
            result = _extract_json(reply)
            if result is None:
                log.warning("%s returned no JSON (%r)", name, str(reply)[:120])
                _emit(on_event, "error", {"step": name, "message": "Unreadable answer."})
                return {"summary": f"{name} returned an unreadable answer.", "error": "BAD_OUTPUT"}
            _emit(on_event, "progress", {"step": name, "status": "ok",
                                         "message": f"{name} ready."})
            return result
        except Exception as exc:  # noqa: BLE001 - degrade, never 500 (spec §1.3)
            log.warning("%s failed (%s)", name, exc)
            _emit(on_event, "error", {"step": name, "message": str(exc) or type(exc).__name__})
            return {
                "summary": f"{name} is unavailable right now — planning without it.",
                "error": type(exc).__name__,
            }

    async def _synthesize(
        self, message: str, plan: PlanRequest, results: dict, on_event: EventSink | None = None
    ) -> str:
        """LLM round 2: structured results → the only free-form prose."""
        payload = json.dumps(
            {"request": message, "plan": plan.model_dump(mode="json"), "results": results},
            ensure_ascii=False,
            default=str,
        )
        config = types.GenerateContentConfig(system_instruction=self.system_prompt)
        try:
            response = await asyncio.wait_for(
                generate_with_backoff(
                    self.client, model=self.model, contents=payload, config=config
                ),
                timeout=SYNTHESIS_TIMEOUT,
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                _emit(on_event, "progress", {"step": "synthesize", "status": "ok",
                                             "message": "Answer ready."})
                return text
        except Exception as exc:  # noqa: BLE001 - best effort, never a 500
            log.warning("synthesis failed (%s)", exc)
            _emit(on_event, "error", {"step": "synthesize", "message": "Using a summary instead."})
        return self._fallback_prose(results)

    @staticmethod
    def _fallback_prose(results: dict) -> str:
        """Deterministic last resort — still a useful answer, no prose LLM."""
        parts: list[str] = []
        weather = results.get("weather") or {}
        places = results.get("places") or {}
        budget = results.get("budget") or {}
        if weather.get("summary"):
            parts.append(str(weather["summary"]))
        if places.get("summary"):
            parts.append(str(places["summary"]))
        for venue in _venues(places):
            parts.append(f"- {venue['name']} ({venue.get('category') or 'venue'})")
        if budget.get("summary"):
            parts.append(str(budget["summary"]))
        check = budget.get("budget") or {}
        if check.get("total") is not None:
            parts.append(f"Estimated total: ${check['total']:g}")
        if results.get("reconciliation"):
            parts.append(str(results["reconciliation"]))
        return " ".join(parts) if parts else "I couldn't reach my tools — please try again."

    # -- the protocol (spec §4.2) --------------------------------------------

    async def run(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        prior_plan: dict[str, Any] | None = None,
        on_event: EventSink | None = None,
    ) -> str:
        """Prose-only entry point for callers that don't need the sections."""
        result = await self.run_structured(message, history, prior_plan, on_event)
        return result.reply

    async def run_structured(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        prior_plan: dict[str, Any] | None = None,
        on_event: EventSink | None = None,
    ) -> ChatResult:
        """Parse, dispatch (weather ∥ places), reconcile, budget, synthesize.

        Returns the prose reply *and* the validated sections behind it. Only
        the parse round sees `history` and the client's last structured plan;
        specialists stay stateless with self-contained tasks (conversation
        memory, spec §10.1 session 2). Progress goes to `on_event` as plain
        `(name, data)` pairs — no queue or other state lives here (§10.1 #3)."""
        plan, question = await self._parse(message, history, prior_plan, on_event)
        if plan is None:
            return ChatResult(reply=question or "Which city should I plan for?")

        # Concurrent dispatch: one specialist failing degrades only its
        # section, never the request (spec §1 principle 3).
        weather_result, places_result = await asyncio.gather(
            self._seat(self.weather, _weather_task(plan), on_event),
            self._seat(self.places, _places_task(plan), on_event),
        )
        weather_result = weather_result or {}
        places_result = places_result or {}

        # Ambiguous geocode / missing recording → relay the specialist's
        # clarifying question instead of inventing a city (spec §4.2 step 1).
        for result in (weather_result, places_result):
            clarification = result.get("clarifying_question")
            if isinstance(clarification, str) and clarification.strip():
                return ChatResult(reply=clarification.strip())

        if weather_result.get("timezone"):
            plan.timezone = str(weather_result["timezone"])

        venues = _venues(places_result)
        results: dict[str, Any] = {"weather": weather_result, "places": places_result}

        # Reconcile. A partial day with a usable good window gets a
        # deterministic relocation first (session 6); only when that isn't
        # possible do we fall back to ONE constrained indoor re-dispatch
        # (spec §4.2 step 5, still the old replace-and-note path).
        feasibility = weather_result.get("feasibility") or {}
        outdoor_bad = feasibility.get("feasible") is False
        window = _feasible_window(feasibility) if outdoor_bad else None
        outdoor_venues = [v for v in venues if _outdoor([v])]
        if outdoor_bad and (plan.indoor_if_rain or outdoor_venues):
            if window and outdoor_venues:
                log.info("reconciling: relocating outdoor stops into %s", window)
                _emit(on_event, "progress", {"step": "relocate", "status": "running",
                                             "message": f"Moving outdoor stops into "
                                                        f"{window['start']}–{window['end']}…"})
                # build_itinerary keeps venue order, so outdoor first means
                # they are scheduled at the start of the day — inside the
                # feasible window — with no extra LLM round or new tool.
                venues = outdoor_venues + [v for v in venues if not _outdoor([v])]
                results["reconciliation"] = (
                    f"Conditions were fine in the {window['start']}–{window['end']} "
                    "window, so the outdoor stop was moved there before the "
                    "rain; no indoor swap was needed."
                )
                _emit(on_event, "progress", {"step": "relocate", "status": "ok",
                                             "message": "Outdoor stops scheduled in the good window."})
            else:
                log.info("reconciling: outdoor infeasible → indoor re-dispatch")
                _emit(on_event, "progress", {"step": "reconcile", "status": "running",
                                             "message": "Finding indoor alternatives…"})
                replacement = await self._seat(
                    self.places, _places_task(plan, indoor=True), on_event
                )
                replacement = replacement or {}
                _emit(on_event, "progress", {"step": "reconcile", "status": "ok",
                                             "message": "Indoor options checked."})
                new_venues = _venues(replacement)
                if new_venues:
                    venues = new_venues
                    results["places"] = replacement
                    results["reconciliation"] = (
                        "Outdoor conditions were infeasible, so the outdoor stops "
                        "were swapped for indoor alternatives."
                    )
                else:
                    results["reconciliation"] = (
                        "Outdoor conditions were infeasible, but no indoor alternatives "
                        "were available — the original venues were kept."
                    )

        # Budget is a SEQUENTIAL phase: it needs the final venue set and
        # the weather feasibility (spec §4.2 steps 3-4).
        budget_result = await self._seat(self.budget, _budget_task(plan, venues), on_event)
        results["budget"] = budget_result or {}
        _emit(on_event, "progress", {"step": "synthesize", "status": "running",
                                     "message": "Writing your answer…"})
        reply = await self._synthesize(message, plan, results, on_event)
        budget = results["budget"]
        return ChatResult(
            reply=reply,
            structured=ChatSections(
                plan=plan.model_dump(mode="json"),
                weather=weather_result,
                venues=venues,
                itinerary=[
                    stop for stop in (budget.get("stops") or []) if isinstance(stop, dict)
                ],
                budget_check=budget.get("budget"),
                reconciliation=results.get("reconciliation"),
            ),
        )
