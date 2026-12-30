"""Places specialist (spec §8, week 3).

A thin BaseAgent config — prompt + tool registry, nothing else (spec §1
design principle 1). All the loop logic lives in agents/base.py; all the
domain logic lives in tools/places_tools.py.
"""

from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, load_prompt
from tools.places_tools import digest_reviews, find_venues, get_venue_details
from tools.registry import ToolRegistry


class PlacesSpecialist(BaseAgent):
    def __init__(self, client: Any = None) -> None:  # client injectable for tests
        super().__init__(
            name="places",
            system_prompt=load_prompt("places"),
            registry=ToolRegistry([find_venues, get_venue_details, digest_reviews]),
            client=client,
        )
