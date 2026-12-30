"""Weather specialist (spec §8, week 2).

A thin BaseAgent config — prompt + tool registry, nothing else (spec §1
design principle 1). All the loop logic lives in agents/base.py; all the
domain logic lives in tools/weather_tools.py.
"""

from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, load_prompt
from tools.registry import ToolRegistry
from tools.weather_tools import classify_activity_feasibility, get_forecast


class WeatherSpecialist(BaseAgent):
    def __init__(self, client: Any = None) -> None:  # client injectable for tests
        super().__init__(
            name="weather",
            system_prompt=load_prompt("weather"),
            registry=ToolRegistry([get_forecast, classify_activity_feasibility]),
            client=client,
        )
