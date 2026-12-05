# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from billing.dates import (
    add_months,
    is_overdue,
    month_key,
    month_keys_between,
    parse_date,
    quarter_key,
)


def test_parse_date() -> None:
    assert parse_date(" 2024-03-09 ") == date(2024, 3, 9)


def test_parse_date_rejects_other_formats() -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        parse_date("03/09/2024")


def test_add_months_clamps_to_the_end_of_the_month() -> None:
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 11, 30), 3) == date(2024, 2, 29)
    assert add_months(date(2024, 3, 15), -3) == date(2023, 12, 15)


def test_keys() -> None:
    assert month_key(date(2024, 3, 9)) == "2024-03"
    assert quarter_key(date(2024, 3, 31)) == "2024-Q1"
    assert quarter_key(date(2024, 4, 1)) == "2024-Q2"


def test_month_keys_between_includes_both_ends() -> None:
    keys = month_keys_between(date(2023, 11, 20), date(2024, 1, 2))
    assert keys == ["2023-11", "2023-12", "2024-01"]


def test_is_overdue_after_the_due_date() -> None:
    assert is_overdue(date(2024, 3, 1), date(2024, 3, 10))


def test_not_overdue_before_the_due_date() -> None:
    assert not is_overdue(date(2024, 3, 10), date(2024, 3, 1))
