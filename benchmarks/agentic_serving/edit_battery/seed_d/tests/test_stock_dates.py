# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from stockroom.dates import (
    add_days,
    days_between,
    format_date,
    is_stale,
    month_key,
    month_range,
    parse_date,
    quarter_key,
    week_key,
    year_key,
)


def test_parse_and_format_round_trip() -> None:
    assert parse_date(" 2024-03-09 ") == date(2024, 3, 9)
    assert format_date(date(2024, 3, 9)) == "2024-03-09"
    with pytest.raises(ValueError, match="want YYYY-MM-DD"):
        parse_date("9 March")


def test_day_arithmetic() -> None:
    assert add_days(date(2024, 2, 27), 3) == date(2024, 3, 1)
    assert days_between(date(2024, 3, 1), date(2024, 3, 10)) == 9
    assert days_between(date(2024, 3, 10), date(2024, 3, 1)) == -9


def test_staleness_needs_more_than_the_limit() -> None:
    assert not is_stale(date(2024, 1, 1), date(2024, 1, 31), 30)
    assert is_stale(date(2024, 1, 1), date(2024, 2, 1), 30)


def test_period_keys() -> None:
    assert month_key(date(2024, 3, 9)) == "2024-03"
    assert quarter_key(date(2024, 3, 9)) == "2024-Q1"
    assert quarter_key(date(2024, 10, 1)) == "2024-Q4"
    assert year_key(date(2024, 3, 9)) == "2024"
    assert week_key(date(2024, 3, 9)) == "2024-W10"


def test_month_range_crosses_a_year_end() -> None:
    assert month_range(date(2023, 11, 20), date(2024, 2, 1)) == [
        "2023-11",
        "2023-12",
        "2024-01",
        "2024-02",
    ]
    assert month_range(date(2024, 5, 1), date(2024, 4, 1)) == []
