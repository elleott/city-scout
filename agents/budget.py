"""Budget planner (spec §8, week 4).

A thin BaseAgent config — prompt + tool registry, nothing else (spec §1
design principle 1). All the loop logic lives in agents/base.py; all the
scheduling and cost logic lives in tools/budget_tools.py (pure, no API).
"""

from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, load_prompt
from tools.budget_tools import build_itinerary, validate_budget
from tools.registry import ToolRegistry


class BudgetPlanner(BaseAgent):
    def __init__(self, client: Any = None) -> None:  # client injectable for tests
        super().__init__(
            name="budget",
            system_prompt=load_prompt("budget"),
            registry=ToolRegistry([build_itinerary, validate_budget]),
            client=client,
        )
