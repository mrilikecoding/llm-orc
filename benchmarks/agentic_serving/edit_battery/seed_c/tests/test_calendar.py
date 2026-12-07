# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from lending.dates import (
    add_days,
    days_between,
    is_late,
    month_key,
    month_range,
    parse_date,
    quarter_key,
    year_key,
)


def test_parse_date_reads_iso_and_rejects_the_rest() -> None:
    assert parse_date(" 2024-03-09 ") == date(2024, 3, 9)
    with pytest.raises(ValueError, match="not a date"):
        parse_date("09/03/2024")


def test_add_days_and_days_between_agree() -> None:
    later = add_days(date(2024, 2, 27), 3)
    assert later == date(2024, 3, 1)
    assert days_between(date(2024, 2, 27), later) == 3
    assert days_between(later, date(2024, 2, 27)) == -3


def test_is_late_only_after_the_due_date() -> None:
    due = date(2024, 3, 10)
    assert not is_late(due, date(2024, 3, 9))
    assert not is_late(due, date(2024, 3, 10))
    assert is_late(due, date(2024, 3, 11))


def test_keys() -> None:
    day = date(2024, 5, 17)
    assert (month_key(day), quarter_key(day), year_key(day)) == (
        "2024-05",
        "2024-Q2",
        "2024",
    )
    assert quarter_key(date(2024, 12, 31)) == "2024-Q4"


def test_month_range_crosses_a_year_end() -> None:
    keys = month_range(date(2023, 11, 20), date(2024, 2, 1))
    assert keys == ["2023-11", "2023-12", "2024-01", "2024-02"]
