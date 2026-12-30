"""Endpoint tests: health, chat (stubbed coordinator), graceful degradation.

Week 4: /chat calls the coordinator once; the keyword-router tests were
deleted with the router (spec §8). The coordinator's own protocol is
tested in test_agents.py with a scripted fake client. Stretch session 1
also asserts the optional `structured` seam and its degrade path (§10.1).
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import main
from agents.coordinator import ChatResult, ChatSections
from main import app


@pytest.fixture(autouse=True)
def clear_rate_limit():
    """The limiter is per-instance state; each test starts with a clean bucket."""
    main._hits.clear()
    yield
    main._hits.clear()


class StubCoordinator:
    def __init__(
        self,
        reply: str = "stub reply",
        fail: bool = False,
        structured: ChatSections | None = None,
        events: list[tuple[str, dict]] | None = None,
    ) -> None:
        self.reply = reply
        self.fail = fail
        self.structured = structured
        self.events = events or []
        self.seen: list[str] = []
        self.structured_calls = 0
        self.plans: list = []

    async def run(self, message: str, history=None, prior_plan=None, on_event=None) -> str:
        return (await self.run_structured(message, history, prior_plan, on_event)).reply

    async def run_structured(
        self, message: str, history=None, prior_plan=None, on_event=None
    ) -> ChatResult:
        self.seen.append(message)
        self.structured_calls += 1
        self.plans.append(prior_plan)
        if self.fail:
            raise RuntimeError("coordinator exploded")  # main.py supplies the error event
        for event, data in self.events:
            if on_event:
                on_event(event, data)
        return ChatResult(reply=self.reply, structured=self.structured)


@pytest.fixture()
def stub_coordinator():
    original = app.state.coordinator
    stub = StubCoordinator()
    app.state.coordinator = stub
    yield stub
    app.state.coordinator = original


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_index_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "City Scout" in resp.text


def test_static_asset_served(client: TestClient) -> None:
    assert client.get("/static/index.html").status_code == 200


def test_static_assets_are_split_out(client: TestClient) -> None:
    """index.html is markup only; styles.css and app.js are separate served
    files referenced with absolute /static/ paths, so the page works from
    both / and /static/index.html. The three result panels are reorganized:
    a full-width map above a two-column route/budget spread. Assistant
    replies are rendered from markdown by markdown.js."""
    index = client.get("/").text
    for asset, marker in (
        ("styles.css", ":root"),
        ("app.js", "applyResult"),
        ("markdown.js", "renderMarkdown"),
    ):
        assert f"/static/{asset}" in index
        resp = client.get(f"/static/{asset}")
        assert resp.status_code == 200
        assert marker in resp.text
    assert "<style>" not in index
    assert "<script>\n" not in index
    for card in ("map-card", "route-card", "budget-card", "day-grid"):
        assert card in index


def test_app_runs_the_coordinator(client: TestClient) -> None:
    """The keyword router is gone; one coordinator owns /chat (spec §4.2)."""
    from agents.coordinator import Coordinator

    assert isinstance(app.state.coordinator, Coordinator)
    assert not hasattr(app.state, "agents")


def test_chat_returns_reply(client: TestClient, stub_coordinator: StubCoordinator) -> None:
    resp = client.post("/chat", json={"message": "plan a day in Denver"})
    assert resp.status_code == 200
    assert resp.json() == {"reply": "stub reply"}  # no structured → key omitted
    assert stub_coordinator.seen == ["plan a day in Denver"]
    assert stub_coordinator.structured_calls == 1  # /chat uses the new seam


def test_chat_returns_structured_sections(
    client: TestClient, stub_coordinator: StubCoordinator
) -> None:
    """Spec §10.1 session 1: every section rides beside the unchanged prose."""
    stub_coordinator.structured = ChatSections(
        plan={"city": "Denver, CO", "date": "2026-11-28", "budget": 50.0},
        weather={"summary": "Cold and dry.", "feasibility": {"feasible": True}},
        venues=[
            {
                "name": "City O' City",
                "latitude": 39.74,
                "longitude": -104.99,
                "matched_by": "keyword",
            }
        ],
        itinerary=[{"name": "City O' City", "start": "09:00", "end": "10:15"}],
        budget_check={"total": 25.0, "within_budget": True, "suggested_cuts": []},
        reconciliation="Outdoor stops were swapped for indoor alternatives.",
    )
    resp = client.post("/chat", json={"message": "plan a day in Denver"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "stub reply"  # prose unchanged
    assert set(body) == {"reply", "structured"}
    sections = body["structured"]
    assert sections["plan"]["city"] == "Denver, CO"
    assert sections["plan"]["budget"] == 50.0
    assert sections["weather"]["feasibility"]["feasible"] is True
    assert sections["venues"][0]["latitude"] == 39.74  # map-pin ready
    assert sections["itinerary"][0]["start"] == "09:00"
    assert sections["budget_check"]["total"] == 25.0
    assert sections["reconciliation"].startswith("Outdoor stops")


def test_chat_forwards_history(client: TestClient, stub_coordinator: StubCoordinator) -> None:
    history = [{"role": "user", "content": "hello"}]
    client.post("/chat", json={"message": "plan a day", "history": history})
    assert stub_coordinator.seen == ["plan a day"]  # endpoint forwards, stub just records


def test_chat_forwards_prior_plan(client: TestClient, stub_coordinator: StubCoordinator) -> None:
    """The UI echoes last turn's structured.plan back for refinement."""
    plan = {"city": "Denver, CO", "date": "2026-11-28", "budget": 50.0}
    resp = client.post("/chat", json={"message": "make dinner cheaper", "plan": plan})
    assert resp.status_code == 200
    assert stub_coordinator.plans == [plan]


def test_chat_degrades_when_coordinator_fails(client: TestClient) -> None:
    original = app.state.coordinator
    app.state.coordinator = StubCoordinator(fail=True)
    try:
        resp = client.post("/chat", json={"message": "hello"})
    finally:
        app.state.coordinator = original
    assert resp.status_code == 200
    assert "try again" in resp.json()["reply"]
    assert "structured" not in resp.json()  # degrade never invents sections


def test_chat_rejects_missing_message(client: TestClient) -> None:
    assert client.post("/chat", json={}).status_code == 422


def _sse_frames(text: str) -> list[tuple[str, dict]]:
    """Split an SSE body into (event, JSON data) pairs."""
    frames = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        frames.append((event, json.loads(data)))
    return frames


def test_chat_stream_emits_ordered_events(
    client: TestClient, stub_coordinator: StubCoordinator
) -> None:
    """Spec §10.1 session 3: progress → error → result, in that order."""
    stub_coordinator.events = [
        ("progress", {"step": "parse", "status": "running", "message": "Understanding…"}),
        ("progress", {"step": "parse", "status": "ok", "message": "Parsed."}),
        ("progress", {"step": "weather", "status": "running", "message": "Checking weather…"}),
        ("error", {"step": "weather", "message": "weather unavailable"}),
    ]
    resp = client.post("/chat/stream", json={"message": "plan a day in Denver"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    frames = _sse_frames(resp.text)
    assert [event for event, _ in frames] == ["progress", "progress", "progress", "error", "result"]
    assert frames[2][1]["message"] == "Checking weather…"
    assert frames[3][1] == {"step": "weather", "message": "weather unavailable"}
    assert frames[-1][1]["reply"] == "stub reply"
    assert stub_coordinator.plans == [None]  # stream forwards the same contract


def test_chat_stream_degrades_with_an_error_event(client: TestClient) -> None:
    original = app.state.coordinator
    app.state.coordinator = StubCoordinator(fail=True)
    try:
        resp = client.post("/chat/stream", json={"message": "hello"})
    finally:
        app.state.coordinator = original
    assert resp.status_code == 200
    frames = _sse_frames(resp.text)
    assert [event for event, _ in frames] == ["error", "result"]
    assert frames[0][1]["step"] == "chat"
    assert "try again" in frames[-1][1]["reply"]


def test_rate_limit_covers_both_chat_endpoints(
    client: TestClient, stub_coordinator: StubCoordinator, monkeypatch
) -> None:
    """Spec §10.1 session 4: the documented limiter is real, on /chat too."""
    monkeypatch.setattr(main, "MAX_CALLS", 2)
    assert client.post("/chat", json={"message": "one"}).status_code == 200
    assert client.post("/chat", json={"message": "two"}).status_code == 200
    limited = client.post("/chat", json={"message": "three"})
    assert limited.status_code == 429
    assert limited.json() == {"detail": "rate limit exceeded"}
    assert client.post("/chat/stream", json={"message": "four"}).status_code == 429
    assert client.get("/health").status_code == 200  # only chat endpoints count
