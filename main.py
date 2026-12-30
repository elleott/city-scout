"""FastAPI app: /chat, /health, static frontend (spec §2, §6.2).

Week 4 wires the real coordinator into /chat: one call parses the request,
dispatches weather + places concurrently, reconciles rain conflicts, runs
the budget planner, and synthesizes the answer. The week-3 keyword router
is gone — the coordinator owns all orchestration (spec §4.2). Stretch
session 1 adds the optional `structured` payload beside `reply`; session 3
adds a streaming sibling, `/chat/stream`, with progress/error events.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from pathlib import Path
from time import monotonic
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.coordinator import ChatResult, Coordinator

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("city-scout")

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="City Scout")

# Tiny per-instance limiter for the public chat endpoints (spec §6.2, session
# 4). It is deliberately in-memory: a real production limit belongs at the
# load balancer / Cloud Armor, but this stops casual quota burn on the demo.
_hits: dict[str, list[float]] = defaultdict(list)
WINDOW, MAX_CALLS = 60, 5  # five chat requests per minute per IP


@app.middleware("http")
async def limit_chat(request: Request, call_next):
    if request.url.path in ("/chat", "/chat/stream"):
        ip = request.client.host if request.client else "unknown"
        now = monotonic()
        calls = _hits[ip]
        calls[:] = [t for t in calls if now - t < WINDOW]
        if len(calls) >= MAX_CALLS:
            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
        calls.append(now)
    return await call_next(request)


# One coordinator holds the three specialist seats. It is stateless apart
# from its client, so a single instance serves every request.
app.state.coordinator = Coordinator()


class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = Field(default_factory=list)
    # The client echoes back last turn's structured.plan so refinements can
    # carry constraints without any server-side conversation state.
    plan: dict[str, Any] | None = None


class ChatResponse(ChatResult):
    """`reply` plus the coordinator's structured sections when they exist.

    `structured` is omitted (not null) on the degrade/short-circuit paths,
    so old clients still see just `{"reply": ...}` (spec §10.1 session 1).
    """


# NB: the health endpoint is /health, NOT /healthz — Google's frontend
# intercepts any /healthz* path on *.run.app URLs and answers with its
# own 1,568-byte HTML 404 before the request reaches this container
# (it never appears in Cloud Logging either). Known trap, spec §6.2.
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        result = await app.state.coordinator.run_structured(
            req.message, req.history, prior_plan=req.plan
        )
    except Exception:  # degrade, never 500 on a live demo
        log.exception("chat failed")
        return ChatResponse(reply="Something went wrong reaching my tools — please try again.")
    return ChatResponse(reply=result.reply, structured=result.structured)


def _sse(event: str, data: dict[str, Any]) -> str:
    """One SSE frame. The wire format lives here; the coordinator only emits
    plain (event, data) pairs via its callback (spec §10.1 session 3)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Same plan as /chat, but deliver progress first and the result last.

    The queue is per request and the sink is handed to the coordinator — no
    global state, no new framework, and /chat itself is unchanged. The UI
    stays untouched here; session 7 consumes these events.
    """
    queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    finished = asyncio.Event()
    result: ChatResult | None = None

    def emit(event: str, data: dict[str, Any]) -> None:
        queue.put_nowait((event, data))

    async def work() -> None:
        nonlocal result
        try:
            result = await app.state.coordinator.run_structured(
                req.message, req.history, prior_plan=req.plan, on_event=emit
            )
        except Exception:  # degrade, never a broken stream on a live demo
            log.exception("stream chat failed")
            emit("error", {"step": "chat", "message": "Coordinator unavailable."})
            result = ChatResult(reply="Something went wrong reaching my tools — please try again.")
        finally:
            finished.set()

    async def frames() -> AsyncIterator[str]:
        task = asyncio.create_task(work())
        try:
            while not finished.is_set() or not queue.empty():
                event, data = await queue.get()
                yield _sse(event, data)
            final = result or ChatResult(reply="I couldn't reach my tools — please try again.")
            yield _sse("result", final.model_dump(mode="json"))
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(frames(), media_type="text/event-stream")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
