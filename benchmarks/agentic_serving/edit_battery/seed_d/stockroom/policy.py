"""Stock rules, read from ``policy.json`` next to this module."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

POLICY_FILE = Path(__file__).with_name("policy.json")
CATEGORIES = ("standard", "perishable", "bulky")


@dataclass(frozen=True)
class Policy:
    lead_days: dict[str, int]
    safety_units: dict[str, int]
    writeoff_percent: dict[str, int]
    default_capacity: int
    stale_after_days: int


@cache
def load_policy() -> Policy:
    raw = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    return Policy(
        lead_days={k: int(v) for k, v in raw["lead_days"].items()},
        safety_units={k: int(v) for k, v in raw["safety_units"].items()},
        writeoff_percent={k: int(v) for k, v in raw["writeoff_percent"].items()},
        default_capacity=int(raw["default_capacity"]),
        stale_after_days=int(raw["stale_after_days"]),
    )


def lead_days_for(category: str) -> int:
    """Days a supplier needs. Unknown categories get the standard lead time."""
    policy = load_policy()
    return policy.lead_days.get(category, policy.lead_days["standard"])


def safety_units_for(category: str) -> int:
    """Units kept on top of the reorder level for this category."""
    policy = load_policy()
    return policy.safety_units.get(category, policy.safety_units["standard"])


def writeoff_percent_for(category: str) -> int:
    """Share of an item's cost that is written off when units go missing."""
    policy = load_policy()
    return policy.writeoff_percent.get(category, policy.writeoff_percent["standard"])


def default_capacity() -> int:
    return load_policy().default_capacity


def stale_after_days() -> int:
    return load_policy().stale_after_days
