"""Money helpers. Amounts are whole cents (int) everywhere in the package."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

_HUNDRED = Decimal(100)


def to_cents(value: str | int | float | Decimal) -> int:
    """Convert a dollar amount to whole cents, rounding half to even."""
    amount = Decimal(str(value)) * _HUNDRED
    return int(amount.quantize(Decimal(1), rounding=ROUND_HALF_EVEN))


def parse_money(text: str) -> int:
    """Parse user input such as "12.50", "$1,200" or "-3" into cents."""
    cleaned = text.strip().replace("$", "").replace(",", "")
    try:
        return to_cents(Decimal(cleaned))
    except InvalidOperation:
        raise ValueError(f"not an amount: {text!r}") from None


def round_cents(value: Decimal, rounding: str = ROUND_HALF_EVEN) -> int:
    """Round a Decimal number of cents to a whole number of cents."""
    return int(value.quantize(Decimal(1), rounding=rounding))


def format_money(cents: int) -> str:
    """Format cents for display: 123456 becomes "$1,234.56"."""
    sign = "-" if cents < 0 else ""
    dollars, rest = divmod(abs(cents), 100)
    return f"{sign}${dollars:,}.{rest:02d}"


def plain_amount(cents: int) -> str:
    """Format cents as a bare decimal number for files: 123456 -> "1234.56"."""
    sign = "-" if cents < 0 else ""
    dollars, rest = divmod(abs(cents), 100)
    return f"{sign}{dollars}.{rest:02d}"
