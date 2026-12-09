"""Revised draft's illustrative tomato profile, not an agricultural field policy."""
from __future__ import annotations

import json
from pathlib import Path

from . import reference as ref


def load_profile() -> dict:
    """Return a fresh, independent copy of the versioned simulation configuration."""
    with Path(__file__).with_name("profile.json").open(encoding="utf-8") as source:
        return json.load(source)
