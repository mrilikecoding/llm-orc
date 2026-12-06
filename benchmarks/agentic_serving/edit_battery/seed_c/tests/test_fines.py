# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from lend_helpers import make_book, make_loan, make_member
from lending.fines import days_late, describe_fine, loan_fine
from lending.money import format_fine, plain_amount, to_cents

LATE = make_loan(borrowed=date(2024, 2, 20), days=20, returned=date(2024, 3, 20))
ON_TIME = make_loan(borrowed=date(2024, 3, 1), days=21, returned=date(2024, 3, 22))


def test_to_cents_rounds_half_to_even() -> None:
    assert to_cents("$1.50") == 150
    assert to_cents("2") == 200
    assert to_cents("0.125") == 12
    assert to_cents("0.135") == 14
    with pytest.raises(ValueError, match="not an amount"):
        to_cents("a lot")


def test_money_formats() -> None:
    assert format_fine(123456) == "$1,234.56"
    assert format_fine(5) == "$0.05"
    assert format_fine(-250) == "-$2.50"
    assert plain_amount(150) == "1.50"
    assert plain_amount(-7) == "-0.07"


def test_days_late_counts_to_the_return_date() -> None:
    assert days_late(LATE, date(2024, 6, 1)) == 9
    assert days_late(ON_TIME, date(2024, 6, 1)) == 0


def test_an_open_loan_counts_to_today() -> None:
    loan = make_loan(borrowed=date(2024, 3, 1), days=21)
    assert days_late(loan, date(2024, 3, 22)) == 0
    assert days_late(loan, date(2024, 4, 1)) == 10


@pytest.mark.parametrize(
    ("kind", "cents"), [("adult", 225), ("junior", 90), ("senior", 135)]
)
def test_the_daily_rate_depends_on_the_member_kind(kind: str, cents: int) -> None:
    member = make_member(kind=kind)
    assert loan_fine(LATE, member, date(2024, 6, 1)) == cents


def test_no_fine_for_a_loan_that_came_back_in_time() -> None:
    assert loan_fine(ON_TIME, make_member(), date(2024, 6, 1)) == 0


def test_describe_fine() -> None:
    book = make_book(title="Emma")
    text = describe_fine(LATE, make_member(), book, date(2024, 6, 1))
    assert text == "Emma: 9 days late, fine $2.25"
    assert describe_fine(ON_TIME, make_member(), book, date(2024, 6, 1)) == (
        "Emma: no fine"
    )
