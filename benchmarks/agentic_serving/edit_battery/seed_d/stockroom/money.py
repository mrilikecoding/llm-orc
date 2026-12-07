"""Money is whole cents inside the code and dollars on screen."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation


def to_cents(text: str) -> int:
    """Parse "$1.50", "1.5" or "2" into cents, rounding half to even."""
    cleaned = text.strip().replace("$", "").replace(",", "")
    try:
        amount = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"not an amount: {text!r}") from exc
    return int((amount * 100).quantize(Decimal(1), rounding=ROUND_HALF_EVEN))


def plain_amount(cents: int) -> str:
    """Cents as digits with two decimals and no symbol: 150 -> "1.50"."""
    sign = "-" if cents < 0 else ""
    whole, part = divmod(abs(cents), 100)
    return f"{sign}{whole}.{part:02d}"


def format_money(cents: int) -> str:
    """Cents as dollars for people: 123456 -> "$1,234.56", -250 -> "-$2.50"."""
    sign = "-" if cents < 0 else ""
    whole, part = divmod(abs(cents), 100)
    return f"{sign}${whole:,}.{part:02d}"
