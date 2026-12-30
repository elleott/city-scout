"""settings.py — the ONLY module in the project that reads os.environ.

Fail-fast on required keys (spec §6.3): a missing key should crash at
import with a clear error, not at the first deploy. Tests stay hermetic
because tests/conftest.py sets dummy values before anything imports this
module; local dev reads the gitignored .env via load_dotenv() (which never
overrides vars already set).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]               # fail fast if missing
GOOGLE_MAPS_API_KEY = os.environ["GOOGLE_MAPS_API_KEY"]     # fail fast if missing
OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY")  # optional adapter
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
# The three specialists (and the nested review digest) can run on a smaller
# model. Blank/absent falls back to GEMINI_MODEL, so an unset deployment keeps
# today's behavior. `gemini-3.5-flash-lite` was confirmed via models.list.
SPECIALIST_GEMINI_MODEL = os.environ.get("SPECIALIST_GEMINI_MODEL") or GEMINI_MODEL
MOCK_MODE = os.environ.get("MOCK_MODE") == "1"
