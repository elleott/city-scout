"""Agent loop tests with a scripted fake Gemini client (spec §7).

The fake mirrors only what BaseAgent touches: client.aio.models
.generate_content(**kwargs) returning objects with .function_calls and
.text — using real types.FunctionCall so message plumbing is exercised
against the actual SDK shapes.
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

from google.genai import types

from agents import base
from agents.base import MAX_ITERATIONS, BaseAgent
from tools.registry import ToolError, ToolRegistry, tool

# -- fake client -----------------------------------------------------------


def text_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(function_calls=[], text=text)


def call_response(*calls: types.FunctionCall) -> SimpleNamespace:
    return SimpleNamespace(function_calls=list(calls), text=None)


def fc(name: str, args: dict | None = None) -> types.FunctionCall:
    return types.FunctionCall(name=name, args=args or {})


class FakeAioModels:
    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    async def generate_content(self, *, model, contents, config) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self.script:
            raise AssertionError("fake LLM script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, script: list) -> None:
        self.aio = SimpleNamespace(models=FakeAioModels(script))


def make_agent(script: list, registry: ToolRegistry | None = None) -> BaseAgent:
    return BaseAgent(
        name="test",
        system_prompt="system",
        registry=registry or ToolRegistry(),
        client=FakeClient(script),
    )


def responses_of(call: dict) -> list:
    """FunctionResponse payloads from the last content of a recorded call."""
    return [
        p.function_response.response
        for p in call["contents"][-1].parts
        if p.function_response is not None
    ]


# -- tests -----------------------------------------------------------------


async def test_direct_answer_no_tools() -> None:
    agent = make_agent([text_response("hello")])
    assert await agent.run("hi") == "hello"
    assert agent.client.aio.models.calls[0]["config"].tools is None


async def test_tool_call_then_final_answer() -> None:
    seen: list[str] = []

    @tool
    def record(value: str) -> str:
        """Record a value."""
        seen.append(value)
        return "recorded"

    agent = make_agent(
        [call_response(fc("record", {"value": "x"})), text_response("done")],
        ToolRegistry([record]),
    )
    assert await agent.run("go") == "done"
    assert seen == ["x"]

    calls = agent.client.aio.models.calls
    # First call offered the tool...
    assert [d.name for d in calls[0]["config"].tools[0].function_declarations] == ["record"]
    # ...second call's history ends with the function response payload.
    assert responses_of(calls[1]) == [{"result": "recorded"}]


async def test_tool_error_is_data_not_crash() -> None:
    @tool
    def failing() -> str:
        """Always fails."""
        raise ToolError("bad date")

    agent = make_agent(
        [call_response(fc("failing")), text_response("handled")],
        ToolRegistry([failing]),
    )
    assert await agent.run("go") == "handled"
    assert responses_of(agent.client.aio.models.calls[1]) == [
        {"error": "TOOL_ERROR", "message": "bad date"}
    ]


async def test_unknown_tool_reports_error_as_data() -> None:
    agent = make_agent(
        [call_response(fc("nope")), text_response("recovered")],
        ToolRegistry(),
    )
    assert await agent.run("go") == "recovered"
    assert responses_of(agent.client.aio.models.calls[1]) == [
        {"error": "TOOL_ERROR", "message": "unknown tool: nope"}
    ]


async def test_per_tool_timeout_is_enforced_and_reported() -> None:
    """A tool may declare its own budget (@tool(timeout=...)); one that
    blows it comes back as error-as-data, not a crash.

    NB: one tool per run — the fake client records the *live* contents
    list, so a multi-call run's history would be overwritten by the time
    we read it (other tests depend on that aliasing)."""
    import time

    @tool(timeout=0.01)
    def slow() -> str:
        """Takes longer than its declared budget."""
        time.sleep(0.05)
        return "done"

    @tool(timeout=2.0)
    def patient() -> str:
        """Has room to finish."""
        time.sleep(0.05)
        return "done"

    timed_out = make_agent(
        [call_response(fc("slow")), text_response("ok")], ToolRegistry([slow])
    )
    assert await timed_out.run("go") == "ok"
    assert responses_of(timed_out.client.aio.models.calls[1]) == [
        {"error": "TOOL_TIMEOUT", "message": "slow exceeded 0.01s"}
    ]

    finished = make_agent(
        [call_response(fc("patient")), text_response("ok")], ToolRegistry([patient])
    )
    assert await finished.run("go") == "ok"
    assert responses_of(finished.client.aio.models.calls[1]) == [{"result": "done"}]


async def test_iteration_cap_forces_best_effort(monkeypatch) -> None:
    monkeypatch.setattr(base, "BACKOFF_DELAYS", (0.0, 0.0))
    script = [call_response(fc("whatever")) for _ in range(MAX_ITERATIONS)]
    script.append(text_response("best effort summary"))
    agent = make_agent(script)

    assert await agent.run("go") == "best effort summary"
    calls = agent.client.aio.models.calls
    assert len(calls) == MAX_ITERATIONS + 1  # cap + one forced no-tools call
    assert calls[-1]["config"].tools is None


async def test_429_backoff_then_success(monkeypatch) -> None:
    monkeypatch.setattr(base, "BACKOFF_DELAYS", (0.0, 0.0))

    class FakeRateLimit(Exception):
        code = 429

    agent = make_agent([FakeRateLimit("429 RESOURCE_EXHAUSTED"), text_response("ok")])
    assert await agent.run("hi") == "ok"
    assert len(agent.client.aio.models.calls) == 2


async def test_history_is_replayed() -> None:
    agent = make_agent([text_response("again")])
    await agent.run(
        "second question",
        history=[
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
        ],
    )
    contents = agent.client.aio.models.calls[0]["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[0].parts[0].text == "first question"


async def test_thought_signature_preserved_when_model_turn_echoed() -> None:
    """Gemini 400s ("Function call is missing a thought_signature") when a
    model turn carrying functionCall parts is rebuilt instead of echoed —
    the exact production bug this guards against."""
    @tool
    def record(value: str) -> str:
        """Record a value."""
        return "recorded"

    original = types.Part(
        function_call=types.FunctionCall(name="record", args={"value": "x"}),
        thought_signature=b"sig-abc",
    )
    signed_response = SimpleNamespace(
        function_calls=[original.function_call],
        text=None,
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[original]))],
    )
    agent = make_agent(
        [signed_response, text_response("done")], ToolRegistry([record])
    )
    assert await agent.run("go") == "done"

    model_turn = agent.client.aio.models.calls[1]["contents"][-2]
    assert model_turn.role == "model"
    echoed = model_turn.parts[0]
    assert echoed.function_call.name == "record"
    # A rebuilt Part(function_call=...) would carry thought_signature None.
    assert echoed.thought_signature == original.thought_signature
    assert echoed.thought_signature  # non-empty: the whole point


# -- weather specialist (week 2) ---------------------------------------------


def make_weather_specialist(script: list):
    from agents.weather import WeatherSpecialist

    return WeatherSpecialist(client=FakeClient(script))


def future_date() -> str:
    """A date safely inside the forecast horizon for any wall-clock time."""
    return (date.today() + timedelta(days=3)).isoformat()


def test_weather_specialist_wiring() -> None:
    """Thin config only: name, versioned prompt, exactly the two tools
    from spec §3.1 (7-tool budget across 3 specialists)."""
    specialist = make_weather_specialist([])
    assert specialist.name == "weather"
    assert [s["name"] for s in specialist.registry.schemas()] == [
        "get_forecast",
        "classify_activity_feasibility",
    ]
    # Prompt comes from prompts/weather.md, not an inline string (§4.3).
    assert "get_forecast" in specialist.system_prompt
    assert "JSON object" in specialist.system_prompt


async def test_weather_specialist_loop_gets_a_structured_answer(
    fake_weather_http,
) -> None:
    """Scripted Gemini: ask for the forecast → tool runs against the
    recorded fixture → specialist answers. Asserts on the STRUCTURED
    function-response payload, not prose (spec §7)."""
    specialist = make_weather_specialist(
        [
            call_response(
                fc("get_forecast", {"location": "Denver, CO", "date": future_date()})
            ),
            text_response('{"summary": "clear and mild, high near 9C"}'),
        ]
    )
    reply = await specialist.run("What's the weather in Denver?")
    assert reply == '{"summary": "clear and mild, high near 9C"}'

    payloads = responses_of(specialist.client.aio.models.calls[1])
    assert len(payloads) == 1
    assert payloads[0]["timezone"] == "America/Denver"
    assert len(payloads[0]["hourly"]) == 24
    assert payloads[0]["resolved"].startswith("Denver, Colorado")


async def test_weather_specialist_surfaces_ambiguity_as_data(
    fake_weather_http,
) -> None:
    """The ambiguity ToolError reaches the model as an error payload —
    exactly what the prompt tells it to turn into clarifying_question."""
    specialist = make_weather_specialist(
        [
            call_response(fc("get_forecast", {"location": "Portland", "date": future_date()})),
            text_response('{"clarifying_question": "Portland, Oregon or Portland, Maine?"}'),
        ]
    )
    reply = await specialist.run("Weather in Portland?")
    assert "Portland, Maine" in reply

    payloads = responses_of(specialist.client.aio.models.calls[1])
    assert payloads[0]["error"] == "TOOL_ERROR"
    assert "ambiguous" in payloads[0]["message"]


# -- places specialist (week 3) ----------------------------------------------


def make_places_specialist(script: list):
    from agents.places import PlacesSpecialist

    return PlacesSpecialist(client=FakeClient(script))


def test_places_specialist_wiring() -> None:
    """Thin config only: name, versioned prompt, exactly the three tools
    from spec §3.2 (7 tools across 3 specialists, hard cap 11)."""
    specialist = make_places_specialist([])
    assert specialist.name == "places"
    assert [s["name"] for s in specialist.registry.schemas()] == [
        "find_venues",
        "get_venue_details",
        "digest_reviews",
    ]
    # Prompt comes from prompts/places.md, not an inline string (§4.3).
    assert "find_venues" in specialist.system_prompt
    assert "JSON object" in specialist.system_prompt
    assert "clarifying_question" in specialist.system_prompt
    # The flagship tool claims a longer budget than the 5s default.
    assert specialist.registry.timeout_for("digest_reviews") > specialist.registry.timeout_for(
        "find_venues"
    )


async def test_places_specialist_loop_returns_structured_venues(fake_places_http) -> None:
    """Scripted Gemini: ask for venues → tool runs against the recorded
    payload → specialist answers. Asserts on the STRUCTURED
    function-response payload, not prose (spec §7)."""
    specialist = make_places_specialist(
        [
            call_response(
                fc(
                    "find_venues",
                    {"city": "Denver, CO", "category": "restaurant",
                     "preferences": ["vegetarian"]},
                )
            ),
            text_response('{"venues": [{"place_id": "pid_city"}], "summary": "ok"}'),
        ]
    )
    reply = await specialist.run("Vegetarian places in Denver?")
    assert reply == '{"venues": [{"place_id": "pid_city"}], "summary": "ok"}'

    payload = responses_of(specialist.client.aio.models.calls[1])[0]
    assert "result" in payload
    venues = payload["result"]
    assert len(venues) == 5
    # The keyword heuristic promoted the vegetarian venue to the top.
    assert venues[0]["place_id"] == "pid_city"
    assert venues[0]["matched_by"] == "keyword"


async def test_places_specialist_surfaces_a_missing_recording_as_data(
    monkeypatch,
) -> None:
    """MOCK_MODE with no recording comes back as an error payload —
    exactly what prompts/places.md tells the model to report plainly.

    NB: no fake_places_http here — that fixture REPLACES _request_json
    wholesale, which would bypass the MOCK_MODE branch we want to hit."""
    from tools import places_tools

    monkeypatch.setattr(places_tools, "MOCK_MODE", True)
    specialist = make_places_specialist(
        [
            call_response(
                fc("find_venues", {"city": "Tokyo", "category": "ramen",
                                   "preferences": []})
            ),
            text_response('{"clarifying_question": "I only have Denver recordings right now."}'),
        ]
    )
    reply = await specialist.run("Ramen in Tokyo?")
    assert "Denver recordings" in reply

    payload = responses_of(specialist.client.aio.models.calls[1])[0]
    assert payload["error"] == "TOOL_ERROR"
    assert "MOCK_MODE" in payload["message"]


# -- coordinator (week 4) -----------------------------------------------------
# The coordinator's control flow is plain Python; only parse + synthesis
# touch the LLM. Stub specialists return canned JSON and record their task
# messages, so every branch of the protocol is deterministic (spec §7).


def test_coordinator_tool_budget() -> None:
    """Seven specialist tools (hard cap 11, spec §9) plus the coordinator's
    parse function, which is a Tool only to reuse the schema generator —
    it lives in no specialist registry."""
    from agents.budget import BudgetPlanner
    from agents.coordinator import submit_plan
    from agents.places import PlacesSpecialist
    from agents.weather import WeatherSpecialist

    names = (
        [s["name"] for s in WeatherSpecialist(client=None).registry.schemas()]
        + [s["name"] for s in PlacesSpecialist(client=None).registry.schemas()]
        + [s["name"] for s in BudgetPlanner(client=None).registry.schemas()]
    )
    assert len(names) == 7
    assert submit_plan.schema()["name"] == "submit_plan"
    assert submit_plan.schema()["parameters"]["required"] == ["city"]


import json

from agents.coordinator import MAX_HISTORY_CHARS, Coordinator, PlanRequest


class StubSeat:
    """A stand-in for a specialist: records the task, returns canned JSON."""

    def __init__(self, name: str, reply: str | None, *, fail: Exception | None = None) -> None:
        self.name = name
        self.reply = reply or json.dumps({"summary": f"{name} ok"})
        self.fail = fail
        self.tasks: list[str] = []
        self.history_args: list = []

    async def run(self, task: str, history=None) -> str:
        self.tasks.append(task)
        self.history_args.append(history)
        if self.fail:
            raise self.fail
        return self.reply


WEATHER_OK = json.dumps(
    {
        "location": "Denver, CO",
        "date": "2026-11-28",
        "timezone": "America/Denver",
        "summary": "Cold but dry.",
        "feasibility": {"feasible": True, "reason": "mild daytime"},
    }
)
WEATHER_RAIN = json.dumps(
    {
        "location": "Denver, CO",
        "date": "2026-11-28",
        "timezone": "America/Denver",
        "summary": "Rain all afternoon.",
        "feasibility": {"feasible": False, "reason": "6 of 9 daytime hours breach rain"},
    }
)
PLACES_OK = json.dumps(
    {
        "city": "Denver, CO",
        "category": "restaurant",
        "venues": [
            {"place_id": "pid_city", "name": "City O' City", "category": "restaurant",
             "latitude": 39.74, "longitude": -104.99, "price_level": "PRICE_LEVEL_MODERATE",
             "rating": 4.5, "matched_by": "keyword", "summary": "Vegetarian diner"},
            {"place_id": "pid_park", "name": "City Park", "category": "park",
             "latitude": 39.75, "longitude": -104.95, "price_level": None,
             "rating": 4.6, "matched_by": "keyword", "summary": "Big park"},
        ],
        "summary": "Two places found.",
    }
)
PLACES_INDOOR = json.dumps(
    {
        "city": "Denver, CO",
        "category": "museum",
        "venues": [
            {"place_id": "pid_museum", "name": "Denver Art Museum", "category": "museum",
             "latitude": 39.736, "longitude": -104.989, "price_level": None,
             "rating": 4.7, "matched_by": "fixture", "summary": "Art museum"},
        ],
        "summary": "Indoor alternative found.",
    }
)
BUDGET_OK = json.dumps(
    {
        "stops": [{"name": "City O' City", "start": "09:00", "end": "10:15",
                   "travel_minutes": 0}],
        "budget": {"total": 25.0, "within_budget": True, "assumptions": [],
                   "suggested_cuts": []},
        "summary": "One stop, $25, under budget.",
    }
)
WEATHER_PARTIAL = json.dumps(
    {
        "location": "Denver, CO",
        "timezone": "America/Denver",
        "summary": "Clear morning, rain from 13:00.",
        "feasibility": {
            "feasible": False,
            "reason": "6 of 10 daytime hours breach outdoor thresholds — 13:00: rain",
            "feasible_hours": ["09:00", "10:00", "11:00", "12:00"],
            "infeasible_hours": [f"{h:02d}:00" for h in range(13, 19)],
        },
    }
)


def parse_call(**overrides) -> types.FunctionCall:
    args = {
        "city": "Denver, CO",
        "date": "2026-11-28",
        "budget": 50,
        "dietary": ["vegetarian"],
        "indoor_if_rain": True,
    }
    args.update(overrides)
    return fc("submit_plan", args)


def make_coordinator(
    script: list,
    *,
    weather_reply: str = WEATHER_OK,
    places_replies: list[str] | None = None,
    budget_reply: str = BUDGET_OK,
    failures: dict[str, Exception] | None = None,
):
    failures = failures or {}
    weather = StubSeat("weather", weather_reply, fail=failures.get("weather"))
    replies = list(places_replies or [PLACES_OK])

    class SequencingPlaces(StubSeat):
        """Returns scripted replies in order — one per dispatch."""

        def __init__(self) -> None:
            super().__init__("places", replies[0], fail=failures.get("places"))
            self.index = 0

        async def run(self, task: str, history=None) -> str:
            self.tasks.append(task)
            self.history_args.append(history)
            if self.fail:
                raise self.fail
            reply = replies[min(self.index, len(replies) - 1)]
            self.index += 1
            return reply

    places = SequencingPlaces()
    budget = StubSeat("budget", budget_reply, fail=failures.get("budget"))
    return Coordinator(
        weather=weather, places=places, budget=budget, client=FakeClient(script)
    ), (weather, places, budget)


def test_coordinator_wiring() -> None:
    """Three specialist seats + the versioned coordinator prompt; parse is
    a function call, not a free-text guess (spec §4.2)."""
    coord, seats = make_coordinator([])
    assert [s.name for s in seats] == ["weather", "places", "budget"]
    assert "submit_plan" in coord.system_prompt
    assert "Job 1" in coord.system_prompt and "Job 2" in coord.system_prompt
    assert "specialists" in coord.system_prompt  # versioned, not inline strings
    assert "carry over" in coord.system_prompt.lower()  # refinement is versioned


def test_specialists_default_to_the_specialist_model() -> None:
    """Spec §10.1 session 4: split model config reaches every seat."""
    from settings import GEMINI_MODEL, SPECIALIST_GEMINI_MODEL

    assert make_agent([]).model == SPECIALIST_GEMINI_MODEL
    assert BaseAgent(
        name="x", system_prompt="s", registry=ToolRegistry(), model="custom", client=None
    ).model == "custom"
    assert make_coordinator([])[0].model == GEMINI_MODEL  # parse/synthesis unchanged
    # PlanRequest carries the spec §4.2 fields with their defaults.
    plan = PlanRequest(city="Denver, CO")
    assert plan.indoor_if_rain is True
    assert plan.dietary == [] and plan.budget is None


async def test_parse_dispatch_budget_synthesize() -> None:
    """The happy path: one parse call, weather ∥ places, then budget,
    then one synthesis call. Assert structure, not prose (spec §7)."""
    coord, (weather, places, budget) = make_coordinator(
        [call_response(parse_call()), text_response("Your day in Denver...")]
    )
    reply = await coord.run("plan a vegetarian day in Denver under $50")

    assert reply == "Your day in Denver..."
    assert len(weather.tasks) == 1 and len(places.tasks) == 1 and len(budget.tasks) == 1
    assert "Denver, CO" in weather.tasks[0] and "2026-11-28" in weather.tasks[0]
    assert "vegetarian" in places.tasks[0]
    # Budget gets the venues the places seat returned, plus the constraints.
    assert "City O' City" in budget.tasks[0] and "$50" in budget.tasks[0]
    assert '"start": "09:00"' in budget.tasks[0]
    # The coordinator's own client saw exactly parse + synthesis.
    assert len(coord.client.aio.models.calls) == 2


async def test_run_structured_exposes_sections_without_changing_prose() -> None:
    """Spec §10.1 session 1: the fake-client path fills every section."""
    coord, _seats = make_coordinator(
        [call_response(parse_call()), text_response("Your day in Denver...")],
        weather_reply=WEATHER_RAIN,
        places_replies=[PLACES_OK, PLACES_INDOOR],
    )
    result = await coord.run_structured("plan a vegetarian day indoors if it rains in Denver")
    assert result.reply == "Your day in Denver..."  # run() still returns prose only
    sections = result.structured
    assert sections is not None
    assert sections.plan["city"] == "Denver, CO"
    assert sections.plan["date"] == "2026-11-28"
    assert sections.weather["timezone"] == "America/Denver"
    assert [v["name"] for v in sections.venues] == ["Denver Art Museum"]  # after repair
    assert sections.itinerary[0]["name"] == "City O' City"
    assert sections.budget_check["total"] == 25.0
    assert "indoor alternatives" in sections.reconciliation


async def test_run_structured_short_circuit_has_no_sections() -> None:
    """A clarifying question returns prose only — no invented structure."""
    coord, seats = make_coordinator([text_response("Which city did you mean?")])
    result = await coord.run_structured("plan a day")
    assert result.reply == "Which city did you mean?"
    assert result.structured is None
    assert all(not seat.tasks for seat in seats)


async def test_parse_replays_prior_plan_and_history_on_refinement() -> None:
    """Spec §10.1 session 2: turn 2's parse sees turn 1's structured plan."""
    coord, (weather, places, budget) = make_coordinator(
        [
            call_response(parse_call()),
            text_response("Day one in Denver..."),
            call_response(parse_call(budget=40)),
            text_response("Cheaper day in Denver..."),
        ]
    )
    first = await coord.run_structured("plan a vegetarian day in Denver under $50")
    history = [
        {"role": "user", "content": "plan a vegetarian day in Denver under $50"},
        {"role": "assistant", "content": first.reply},
    ]
    second = await coord.run_structured(
        "make dinner cheaper", history=history, prior_plan=first.structured.plan
    )

    # A genuine re-plan: constraints carried over, only the budget changed.
    assert second.structured.plan["city"] == "Denver, CO"
    assert second.structured.plan["date"] == "2026-11-28"
    assert second.structured.plan["dietary"] == ["vegetarian"]
    assert second.structured.plan["budget"] == 40.0
    assert "$40" in budget.tasks[1]

    first_parse, second_parse = (
        coord.client.aio.models.calls[0]["contents"],
        coord.client.aio.models.calls[2]["contents"],
    )
    assert len(first_parse) == 1  # turn 1 had no history
    texts = [p.text for c in second_parse for p in c.parts if p.text]
    assert texts[:2] == [history[0]["content"], first.reply]
    assert "Prior plan (JSON)" in texts[2]
    assert '"city": "Denver, CO"' in texts[2]
    assert '"budget": 50.0' in texts[2]
    assert texts[-1] == "make dinner cheaper"
    assert second_parse[-1].role == "user"
    # Specialists stay stateless: no history argument ever reaches a seat.
    assert all(h is None for seat in (weather, places, budget) for h in seat.history_args)


async def test_parse_history_is_bounded_and_skips_empty_turns() -> None:
    """Only the last few messages replay, and each is size-capped."""
    coord, _seats = make_coordinator([call_response(parse_call()), text_response("ok")])
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}
        for i in range(10)
    ]
    history[4] = {"role": "user", "content": "   "}  # inside window but empty
    history[9] = {"role": "assistant", "content": "x" * 5000}
    await coord.run_structured("now", history=history)
    contents = coord.client.aio.models.calls[0]["contents"]
    assert len(contents) == 6  # 5 replayed turns + current message
    assert contents[0].parts[0].text == "turn 5"  # oldest turns dropped
    assert contents[-2].parts[0].text == "x" * MAX_HISTORY_CHARS
    assert contents[-1].parts[0].text == "now"


async def test_run_structured_emits_ordered_progress() -> None:
    """Spec §10.1 session 3: hooks fire from the agent, not just the stub."""
    events: list[tuple[str, dict]] = []
    coord, _seats = make_coordinator([call_response(parse_call()), text_response("ok")])
    await coord.run_structured(
        "plan a day in Denver", on_event=lambda event, data: events.append((event, data))
    )
    running = [d["step"] for e, d in events if e == "progress" and d["status"] == "running"]
    assert running == ["parse", "weather", "places", "budget", "synthesize"]
    assert not [e for e, _ in events if e == "error"]  # no reconcile on fine weather
    assert events[-1] == ("progress", {"step": "synthesize", "status": "ok",
                                        "message": "Answer ready."})


async def test_seat_failure_emits_an_error_event() -> None:
    events: list[tuple[str, dict]] = []
    coord, _seats = make_coordinator(
        [call_response(parse_call()), text_response("Partial.")],
        failures={"weather": RuntimeError("API down")},
    )
    await coord.run_structured(
        "plan a day in Denver", on_event=lambda event, data: events.append((event, data))
    )
    assert any(e == "error" and d["step"] == "weather" for e, d in events)
    assert not any(e == "progress" and d["step"] == "weather" and d["status"] == "ok"
                   for e, d in events)


async def test_parse_error_becomes_a_clarifying_question() -> None:
    coord, seats = make_coordinator([text_response("Which city did you mean?")])
    reply = await coord.run("plan a day")
    assert "Which city" in reply
    assert all(not seat.tasks for seat in seats)  # no dispatch without a plan


async def test_invalid_plan_args_are_not_dispatched() -> None:
    coord, seats = make_coordinator([call_response(parse_call(city=""))])
    reply = await coord.run("plan a day")
    assert "Which city" in reply
    assert all(not seat.tasks for seat in seats)


async def test_specialist_failure_degrades_but_finishes() -> None:
    """One seat dying is data for synthesis, not a 500 (spec §1.3)."""
    coord, (_weather, places, budget) = make_coordinator(
        [call_response(parse_call()), text_response("Partial plan.")],
        failures={"weather": RuntimeError("API down")},
    )
    reply = await coord.run("plan a day in Denver")
    assert reply == "Partial plan."
    assert places.tasks and budget.tasks  # the rest of the flow still ran
    payload = coord.client.aio.models.calls[1]["contents"]
    assert "weather" in payload and "unavailable" in payload.lower()


async def test_specialist_clarifying_question_short_circuits() -> None:
    """Ambiguous geocode is relayed verbatim; no budget or synthesis run."""
    ambiguous = json.dumps({"clarifying_question": "Portland, Oregon or Maine?"})
    coord, (_weather, _places, budget) = make_coordinator(
        [call_response(parse_call()), text_response("never used")],
        weather_reply=ambiguous,
    )
    reply = await coord.run("plan a day in Portland")
    assert reply == "Portland, Oregon or Maine?"
    assert not budget.tasks
    assert len(coord.client.aio.models.calls) == 1


async def test_rain_triggers_one_indoor_reconciliation() -> None:
    """The flagship feedback loop: infeasible outdoor + indoor_if_rain →
    exactly ONE constrained places re-dispatch, and budget uses its result."""
    coord, (_weather, places, budget) = make_coordinator(
        [call_response(parse_call()), text_response("Indoor day.")],
        weather_reply=WEATHER_RAIN,
        places_replies=[PLACES_OK, PLACES_INDOOR],
    )
    reply = await coord.run("plan a vegetarian day indoors if it rains in Denver")
    assert reply == "Indoor day."
    assert len(places.tasks) == 2
    assert "indoor" in places.tasks[1].lower()
    assert "Denver Art Museum" in budget.tasks[0]   # replacement venues
    assert "City O' City" not in budget.tasks[0]
    payload = coord.client.aio.models.calls[1]["contents"]
    assert "reconciliation" in payload and "indoor alternatives" in payload.lower()


async def test_partial_infeasibility_relocates_before_any_indoor_swap() -> None:
    """Spec §10.1 session 6: a good morning moves the outdoor stop first."""
    events: list[tuple[str, dict]] = []
    coord, (_weather, places, budget) = make_coordinator(
        [call_response(parse_call()), text_response("Morning at the park.")],
        weather_reply=WEATHER_PARTIAL,
    )
    result = await coord.run_structured(
        "plan a day in Denver", on_event=lambda e, d: events.append((e, d))
    )
    assert len(places.tasks) == 1  # no indoor re-dispatch at all
    assert "City Park" in budget.tasks[0]
    assert budget.tasks[0].index("City Park") < budget.tasks[0].index("City O' City")
    assert "09:00–13:00" in result.structured.reconciliation  # end is exclusive
    assert "no indoor swap" in result.structured.reconciliation
    assert any(e == "progress" and d["step"] == "relocate" for e, d in events)
    payload = coord.client.aio.models.calls[1]["contents"]
    assert "09:00–13:00" in payload  # synthesis sees the relocation note


def test_feasible_window_requires_two_contiguous_hours() -> None:
    from agents.coordinator import _feasible_window

    assert _feasible_window({"feasible_hours": ["12:00"]}) is None
    assert _feasible_window({}) is None
    assert _feasible_window(
        {"feasible_hours": ["18:00", "09:00", "10:00", "11:00"]}
    ) == {"start": "09:00", "end": "12:00"}


async def test_no_reconciliation_when_weather_is_fine() -> None:
    coord, (_weather, places, _budget) = make_coordinator(
        [call_response(parse_call()), text_response("Sunny day.")],
    )
    await coord.run("plan a day in Denver")
    assert len(places.tasks) == 1  # no feedback round needed


async def test_outdoor_venue_alone_triggers_reconciliation() -> None:
    """Even with indoor_if_rain=false, an outdoor venue + bad forecast
    fires the loop (spec §8 notes: either half of the trigger)."""
    coord, (_weather, places, _budget) = make_coordinator(
        [call_response(parse_call(indoor_if_rain=False)), text_response("Indoor day.")],
        weather_reply=WEATHER_RAIN,
        places_replies=[PLACES_OK, PLACES_INDOOR],
    )
    await coord.run("plan a day in Denver")
    assert len(places.tasks) == 2


async def test_synthesis_failure_falls_back_to_deterministic_prose() -> None:
    """A dead synthesis call still yields a structured summary, never a 500."""
    coord, _seats = make_coordinator([call_response(parse_call())])
    reply = await coord.run("plan a day in Denver")
    assert "City O' City" in reply
    assert "Estimated total: $25" in reply


async def test_malformed_specialist_output_becomes_data() -> None:
    coord, (_weather, _places, budget) = make_coordinator(
        [call_response(parse_call()), text_response("Degraded plan.")],
        weather_reply="not json at all",
    )
    reply = await coord.run("plan a day in Denver")
    assert reply == "Degraded plan."
    assert budget.tasks  # still ran with the other seat's data


def test_extract_json_accepts_fenced_blocks() -> None:
    from agents.coordinator import _extract_json

    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('Here: {"a": 1} thanks') == {"a": 1}
    assert _extract_json("prose") is None
