"""Date helpers. Dates are ``datetime.date`` values and ISO strings on disk."""

from __future__ import annotations

from datetime import date, timedelta


def parse_date(text: str) -> date:
    """Parse YYYY-MM-DD, raising ValueError with the offending text."""
    try:
        return date.fromisoformat(text.strip())
    except ValueError as exc:
        raise ValueError(f"not a date (want YYYY-MM-DD): {text!r}") from exc


def format_date(day: date) -> str:
    return day.isoformat()


def add_days(day: date, days: int) -> date:
    return day + timedelta(days=days)


def days_between(start: date, end: date) -> int:
    """Whole days from start to end; negative when end is earlier."""
    return (end - start).days


def is_stale(last: date, today: date, days: int) -> bool:
    """Nothing has happened for more than ``days`` days."""
    return days_between(last, today) > days


def month_key(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def quarter_key(day: date) -> str:
    return f"{day.year:04d}-Q{(day.month - 1) // 3 + 1}"


def year_key(day: date) -> str:
    return f"{day.year:04d}"


def week_key(day: date) -> str:
    year, number, _ = day.isocalendar()
    return f"{year:04d}-W{number:02d}"


def month_range(start: date, end: date) -> list[str]:
    """Every month key from the month of start to the month of end, inclusive."""
    keys: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        keys.append(f"{year:04d}-{month:02d}")
        month += 1
        if month > 12:
            year, month = year + 1, 1
    return keys
