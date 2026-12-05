"""Date helpers: parsing, month arithmetic, report keys, overdue rule."""

from __future__ import annotations

import calendar
from datetime import date, timedelta


def parse_date(text: str) -> date:
    """Parse an ISO date (YYYY-MM-DD)."""
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        raise ValueError(f"not a date (use YYYY-MM-DD): {text!r}") from None


def format_date(day: date) -> str:
    return day.isoformat()


def add_days(day: date, days: int) -> date:
    return day + timedelta(days=days)


def add_months(day: date, months: int) -> date:
    """Move a date by whole months; a day past the end of the month is clamped."""
    index = day.year * 12 + (day.month - 1) + months
    year, month = divmod(index, 12)
    last = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(day.day, last))


def days_between(start: date, end: date) -> int:
    return (end - start).days


def due_date_for(issued: date, terms_days: int) -> date:
    return add_days(issued, terms_days)


def is_overdue(due: date, today: date) -> bool:
    """An invoice is overdue once the due date has passed."""
    return today > due


def month_key(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def quarter_key(day: date) -> str:
    return f"{day.year:04d}-Q{(day.month - 1) // 3 + 1}"


def year_key(day: date) -> str:
    return f"{day.year:04d}"


def month_keys_between(start: date, end: date) -> list[str]:
    """Every month key from the month of start to the month of end."""
    keys: list[str] = []
    current = date(start.year, start.month, 1)
    while current <= end:
        keys.append(month_key(current))
        current = add_months(current, 1)
    return keys
