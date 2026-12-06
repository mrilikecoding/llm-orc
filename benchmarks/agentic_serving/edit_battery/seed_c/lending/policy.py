"""Lending rules, read from ``policy.json`` next to this module."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

POLICY_FILE = Path(__file__).with_name("policy.json")
MEMBER_KINDS = ("adult", "junior", "senior")


@dataclass(frozen=True)
class Policy:
    loan_days: dict[str, int]
    fine_per_day_cents: dict[str, int]
    max_loans: int
    max_renewals: int
    renewal_days: int


@cache
def load_policy() -> Policy:
    raw = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    return Policy(
        loan_days={k: int(v) for k, v in raw["loan_days"].items()},
        fine_per_day_cents={k: int(v) for k, v in raw["fine_per_day_cents"].items()},
        max_loans=int(raw["max_loans"]),
        max_renewals=int(raw["max_renewals"]),
        renewal_days=int(raw["renewal_days"]),
    )


def loan_days_for(kind: str) -> int:
    """Days a member of this kind may keep a book. Unknown kinds get the adult term."""
    policy = load_policy()
    return policy.loan_days.get(kind, policy.loan_days["adult"])


def fine_rate_for(kind: str) -> int:
    """Cents per day late for a member of this kind."""
    policy = load_policy()
    return policy.fine_per_day_cents.get(kind, policy.fine_per_day_cents["adult"])


def max_loans() -> int:
    return load_policy().max_loans


def max_renewals() -> int:
    return load_policy().max_renewals


def renewal_days() -> int:
    return load_policy().renewal_days
