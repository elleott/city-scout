"""Tool base class and registry (tools/registry.py).

Tools are dumb and deterministic; intelligence lives in the agents.
This module turns a plain Python function into:
  1. a JSON schema the LLM sees (provider-agnostic, lowercase types), and
  2. an executor that converts exceptions into error-as-data payloads the
     LLM can react to instead of crashing the request (spec §4.1).

Provider-specific formatting (e.g. Gemini's uppercase type names) happens
at the provider boundary in agents/base.py — never here.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel

# JSON type names for the small set of annotations our tools use.
_JSON_TYPES: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


class ToolError(Exception):
    """Known, explainable tool failure (bad date, unknown location, ...).

    Raise it inside a tool on purpose; the message is fed back to the LLM
    as data so it can react (e.g. retry with different arguments)."""


# Default per-tool budget (spec §4.1's 5s). A tool that runs its own LLM
# call inside (digest_reviews) overrides it via @tool(timeout=...) — a
# nested Gemini call measurably takes 5–8s and would be killed otherwise.
DEFAULT_TIMEOUT = 5.0


def _annotation_schema(annotation: Any) -> dict[str, Any]:
    """Map the type hints our tools use onto JSON Schema dicts."""
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        # Pydantic model → object schema, so the LLM sees the structured
        # shape (spec §3.1: "structured — NOT a JSON string").
        fields = annotation.model_fields
        return {
            "type": "object",
            "properties": {
                name: _annotation_schema(field.annotation)
                for name, field in fields.items()
            },
            "required": [name for name, field in fields.items() if field.is_required()],
        }
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        item = _annotation_schema(args[0]) if args else {}
        return {"type": "array", "items": item}
    if origin is dict:
        return {"type": "object"}
    if origin in (Union, UnionType):  # Optional[X] / X | None
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_schema(non_none[0])
    return {}  # absent or exotic hint: leave it to the LLM


def _jsonable(result: Any) -> Any:
    """Normalize a tool's return value into something JSON-serializable.

    Pydantic models and dataclasses are dumped (their structured-output
    shape is part of the tool contract, spec §1 principle 4); lists and
    dicts are walked so nested models are dumped too — `find_venues`
    returns `list[Venue]`, and a bare dump would hand the LLM (and any
    `json.dumps` caller) live model instances; anything non-dict is
    wrapped so it fits a FunctionResponse payload."""
    if isinstance(result, BaseModel):
        return result.model_dump()
    if is_dataclass(result) and not isinstance(result, type):
        return asdict(result)
    if isinstance(result, dict):
        return {k: _jsonable(v) for k, v in result.items()}
    if isinstance(result, (list, tuple)):
        return [_jsonable(v) for v in result]
    return {"result": result}


@dataclass
class Tool:
    fn: Callable[..., Any]
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema, always {"type": "object", ...}
    timeout: float = DEFAULT_TIMEOUT  # seconds; BaseAgent enforces it

    @classmethod
    def from_function(cls, fn: Callable[..., Any], *, timeout: float = DEFAULT_TIMEOUT) -> Tool:
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in sig.parameters.items():
            schema = _annotation_schema(hints.get(pname))
            if param.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                schema = {**schema, "default": param.default}
            properties[pname] = schema
        return cls(
            fn=fn,
            name=fn.__name__,
            description=(inspect.getdoc(fn) or "").strip(),
            parameters={"type": "object", "properties": properties, "required": required},
            timeout=timeout,
        )

    def schema(self) -> dict[str, Any]:
        """The function-calling shape the LLM sees."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def execute(self, args: dict[str, Any]) -> Any:
        """Run the tool; NEVER raise — errors come back as data (spec §4.1)."""
        try:
            result = _jsonable(self.fn(**args))
            # A FunctionResponse payload must be an object, so a bare list
            # (`find_venues` → `list[Venue]`) gets wrapped — now a list of
            # plain dicts rather than live model instances.
            return result if isinstance(result, dict) else {"result": result}
        except ToolError as exc:
            return {"error": "TOOL_ERROR", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 - error-as-data by design
            return {"error": "TOOL_ERROR", "message": f"{type(exc).__name__}: {exc}"}


def tool(fn: Callable[..., Any] | None = None, *, timeout: float = DEFAULT_TIMEOUT):
    """Decorator: @tool turns a plain function into a Tool (spec §3).

    Bare (`@tool`) or parameterized (`@tool(timeout=20)`) — the latter is
    for tools whose work is slower than DEFAULT_TIMEOUT (spec §4.1)."""
    if fn is None:
        return lambda f: Tool.from_function(f, timeout=timeout)
    return Tool.from_function(fn, timeout=timeout)


class ToolRegistry:
    """A specialist's toolset: named schemas out, error-as-data in."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, t: Tool) -> None:
        if t.name in self._tools:
            raise ValueError(f"duplicate tool name: {t.name}")
        self._tools[t.name] = t

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def timeout_for(self, name: str) -> float:
        """Per-tool timeout; unknown names fall back to the default."""
        t = self._tools.get(name)
        return t.timeout if t else DEFAULT_TIMEOUT

    def execute(self, name: str, args: dict[str, Any]) -> Any:
        t = self._tools.get(name)
        if t is None:
            return {"error": "TOOL_ERROR", "message": f"unknown tool: {name}"}
        return t.execute(args)

    def __len__(self) -> int:
        return len(self._tools)
