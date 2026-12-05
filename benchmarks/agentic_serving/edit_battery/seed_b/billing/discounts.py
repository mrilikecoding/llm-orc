"""Discount codes. A code is either a percentage or a fixed amount off."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .money import round_cents


@dataclass(frozen=True)
class Discount:
    code: str
    kind: str  # "percent" or "fixed"
    value: int  # whole percent, or cents


CODES: dict[str, Discount] = {
    "WELCOME10": Discount("WELCOME10", "percent", 10),
    "LOYAL15": Discount("LOYAL15", "percent", 15),
    "FLAT5": Discount("FLAT5", "fixed", 500),
    "FLAT25": Discount("FLAT25", "fixed", 2500),
}


def is_valid_code(code: str) -> bool:
    return code.upper() in CODES


def lookup(code: str) -> Discount:
    try:
        return CODES[code.upper()]
    except KeyError:
        raise ValueError(f"unknown discount code: {code!r}") from None


def discount_amount(code: str | None, subtotal_cents: int) -> int:
    """Cents taken off a subtotal by a code; never more than the subtotal."""
    if code is None:
        return 0
    discount = lookup(code)
    if discount.kind == "percent":
        off = round_cents(Decimal(subtotal_cents) * discount.value / 100)
    else:
        off = discount.value
    return min(off, subtotal_cents)
