"""Stock counts and what a missing unit costs. Amounts are whole cents."""

from __future__ import annotations

from .models import Item
from .money import format_money
from .policy import writeoff_percent_for


def shortfall(expected: int, counted: int) -> int:
    """Units missing: what the ledger expects minus what was counted."""
    return max(0, expected - counted)


def surplus(expected: int, counted: int) -> int:
    return max(0, counted - expected)


def unit_writeoff(item: Item) -> int:
    """Cents written off for one missing unit of this item."""
    return item.unit_cost_cents * writeoff_percent_for(item.category) // 100


def writeoff_cents(item: Item, expected: int, counted: int) -> int:
    """The write-off for one count: missing units times the unit write-off."""
    return shortfall(expected, counted) * unit_writeoff(item)


def describe_count(item: Item, expected: int, counted: int) -> str:
    short = shortfall(expected, counted)
    if short == 0:
        return f"{item.name}: no shortfall"
    amount = format_money(writeoff_cents(item, expected, counted))
    return f"{item.name}: {short} units short, written off {amount}"
