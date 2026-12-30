"""Recorded API responses, shared by the test suite and MOCK_MODE (spec §3.2).

Fixtures live at the APP ROOT, not under `tests/`: both `.dockerignore`
and `.gcloudignore` exclude `tests/`, so a fixture only tests could see
would never reach the container — and `MOCK_MODE=1` on Cloud Run (the
"quota died mid-grading" insurance policy, spec §3.2) would find nothing.

One directory, two consumers:
  * tests import `load_fixture` and stub the tools' single HTTP seam;
  * the tools themselves call it through `_mock()` when MOCK_MODE=1.
"""

from __future__ import annotations

import json
from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent


def _path(name: str) -> Path:
    return FIXTURES_DIR / f"{name}.json"


def has_fixture(name: str) -> bool:
    return _path(name).is_file()


def load_fixture(name: str) -> dict:
    """Read a recorded response by stem name (no `.json`)."""
    path = _path(name)
    if not path.is_file():
        raise FileNotFoundError(f"no fixture named {name!r} in {FIXTURES_DIR}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_first(*names: str) -> dict | None:
    """First name that was recorded, or None — callers decide the fallback.

    MOCK_MODE's lookup order is always most-specific-first: an exact
    recording beats a category one, which beats the catch-all."""
    for name in names:
        if name and has_fixture(name):
            return load_fixture(name)
    return None


def load_prefix(prefix: str) -> dict | None:
    """First fixture whose stem starts with `prefix`, or None.

    Used where the key isn't knowable up front — a recorded forecast is
    keyed by its own (now stale) date, but any forecast will do."""
    for name in fixture_names():
        if name.startswith(prefix):
            return load_fixture(name)
    return None


def fixture_names() -> list[str]:
    """Every recorded fixture stem — handy for a sanity check in tests."""
    return sorted(p.stem for p in FIXTURES_DIR.glob("*.json"))
