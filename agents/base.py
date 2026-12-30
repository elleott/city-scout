"""BaseAgent — the one shared LLM loop every specialist reuses (spec §4.1).

Gemini shape (google-genai SDK): call the model → execute whatever
function_calls it asks for → feed results back → repeat until it returns
plain text. The loop is deliberately hand-rolled (~40 lines) so the
walkthrough can explain every line.

Cross-cutting behavior, each demo-able:
  * MAX_ITERATIONS cap → one forced no-tools call, then a best-effort answer
  * per-tool timeout, via asyncio.wait_for + to_thread (spec §4.1 default
    5s; a tool declares its own via @tool(timeout=...) — see registry.py)
  * error-as-data: tool failures come back as payloads, never exceptions
  * 429 RESOURCE_EXHAUSTED backoff before giving up (Gemini free tier)
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from settings import GEMINI_API_KEY, SPECIALIST_GEMINI_MODEL
from tools.registry import DEFAULT_TIMEOUT, ToolRegistry

MAX_ITERATIONS = 8
TOOL_TIMEOUT = DEFAULT_TIMEOUT  # fallback when the tool isn't in the registry
BACKOFF_DELAYS = (2.0, 8.0)  # seconds; monkeypatched to (0, 0) in tests
BEST_EFFORT = (
    "I hit my step limit before finishing that — try again and I'll take "
    "another pass at it."
)

log = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(name: str) -> str:
    """Read a versioned system prompt from prompts/<name>.md (spec §4.3)."""
    return (_PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def _is_rate_limit(exc: Exception) -> bool:
    return (
        getattr(exc, "code", None) == 429
        or "RESOURCE_EXHAUSTED" in str(exc)
        or "429" in str(exc)
    )


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Provider boundary: lowercase JSON Schema → Gemini's uppercase types.

    Registry output stays provider-agnostic; this is the only place that
    knows about Gemini's flavor of the schema dialect."""
    out = dict(schema)
    if "type" in out:
        out["type"] = str(out["type"]).upper()
    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: _to_gemini_schema(v) for k, v in out["properties"].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = _to_gemini_schema(out["items"])
    return out


async def generate_with_backoff(
    client: Any, *, model: str, contents: Any, config: Any
) -> Any:
    """One generate_content call with 429 RESOURCE_EXHAUSTED backoff.

    Shared by BaseAgent's loop and the coordinator's two LLM rounds
    (parse + synthesis): a free-tier 429 doesn't care who called, and the
    eval matrix's quota case must degrade for the whole request, not just
    the specialists."""
    for attempt in range(len(BACKOFF_DELAYS) + 1):
        try:
            return await client.aio.models.generate_content(
                model=model, contents=contents, config=config
            )
        except Exception as exc:
            if attempt < len(BACKOFF_DELAYS) and _is_rate_limit(exc):
                delay = BACKOFF_DELAYS[attempt]
                log.warning("rate limited (%s); backing off %.1fs", exc, delay)
                await asyncio.sleep(delay)
                continue
            raise
    raise AssertionError("unreachable")


def function_declaration(schema: dict[str, Any]) -> types.FunctionDeclaration:
    """Provider boundary, public for the coordinator's parse step: a
    registry JSON schema → the Gemini FunctionDeclaration shape."""
    return types.FunctionDeclaration(
        name=schema["name"],
        description=schema["description"] or None,
        parameters=_to_gemini_schema(schema["parameters"]),
    )


class BaseAgent:
    def __init__(
        self,
        name: str,
        system_prompt: str,
        registry: ToolRegistry,
        model: str | None = None,
        client: Any = None,  # injectable for tests (fake Gemini client)
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.registry = registry
        self.model = model or SPECIALIST_GEMINI_MODEL
        self.client = client or genai.Client(api_key=GEMINI_API_KEY)

    # -- provider boundary -------------------------------------------------

    def _declarations(self) -> list[types.FunctionDeclaration]:
        return [function_declaration(s) for s in self.registry.schemas()]

    async def _generate(self, contents: list[types.Content], *, use_tools: bool) -> Any:
        decls = self._declarations() if use_tools else []
        config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
        )
        return await generate_with_backoff(
            self.client, model=self.model, contents=contents, config=config
        )

    # -- message plumbing --------------------------------------------------

    @staticmethod
    def _to_contents(message: str, history: list[dict[str, str]] | None) -> list[types.Content]:
        contents: list[types.Content] = []
        for item in history or []:
            text = (item.get("content") or "").strip()
            if not text:
                continue
            role = "user" if item.get("role") == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
        contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
        return contents

    async def _execute(self, call: types.FunctionCall) -> dict[str, Any]:
        timeout = self.registry.timeout_for(call.name)
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(self.registry.execute, call.name, dict(call.args or {})),
                timeout=timeout,
            )
            return result if isinstance(result, dict) else {"result": result}
        except TimeoutError:
            return {
                "error": "TOOL_TIMEOUT",
                "message": f"{call.name} exceeded {timeout:g}s",
            }

    # -- the loop ----------------------------------------------------------

    async def run(self, message: str, history: list[dict[str, str]] | None = None) -> str:
        contents = self._to_contents(message, history)

        for _ in range(MAX_ITERATIONS):
            response = await self._generate(contents, use_tools=True)
            calls = response.function_calls or []
            if not calls:
                return response.text or ""

            # Echo the model's turn back VERBATIM, then answer the calls.
            # Gemini's thinking models stamp each functionCall part with a
            # thought_signature; rebuilding parts from response.function_calls
            # strips it, and the API rejects the NEXT request with
            # 400 INVALID_ARGUMENT ("missing a thought_signature"). Responses
            # without raw parts (tests' minimal fakes) fall back to rebuild.
            candidates = getattr(response, "candidates", None) or []
            model_content = getattr(candidates[0], "content", None) if candidates else None
            model_parts = getattr(model_content, "parts", None) or []
            if not model_parts:
                model_parts = [types.Part(function_call=c) for c in calls]
            contents.append(types.Content(role="model", parts=model_parts))
            parts = []
            for call in calls:
                payload = await self._execute(call)
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=call.name, response=payload
                        )
                    )
                )
            contents.append(types.Content(role="user", parts=parts))

        # Iteration cap: one last call with tools stripped → forced prose.
        try:
            final = await self._generate(contents, use_tools=False)
            if final.text:
                return final.text
        except Exception:  # best effort means best effort
            log.exception("%s: best-effort call failed", self.name)
        return BEST_EFFORT
