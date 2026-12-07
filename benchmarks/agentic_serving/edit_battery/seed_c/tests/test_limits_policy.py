# mypy: ignore-errors
from __future__ import annotations

from datetime import date

from lend_helpers import make_loan
from lending import policy
from lending.limits import can_borrow, loans_remaining, open_loan_count


def test_the_policy_file_is_read() -> None:
    assert policy.max_loans() == 5
    assert policy.max_renewals() == 2
    assert policy.renewal_days() == 14
    assert policy.loan_days_for("senior") == 28
    assert policy.fine_rate_for("junior") == 10


def test_an_unknown_member_kind_gets_the_adult_terms() -> None:
    assert policy.loan_days_for("visitor") == policy.loan_days_for("adult")
    assert policy.fine_rate_for("visitor") == policy.fine_rate_for("adult")


def test_open_loan_count_ignores_returned_loans_and_other_members() -> None:
    loans = [
        make_loan(1, "B001", "M001"),
        make_loan(2, "B002", "M001", returned=date(2024, 3, 5)),
        make_loan(3, "B003", "M002"),
    ]
    assert open_loan_count(loans, "M001") == 1


def test_a_member_with_few_books_can_borrow() -> None:
    assert can_borrow(0, 5)
    assert can_borrow(2, 5)


def test_a_member_far_over_the_limit_cannot_borrow() -> None:
    assert not can_borrow(8, 5)


def test_loans_remaining_never_goes_below_zero() -> None:
    assert loans_remaining(2, 5) == 3
    assert loans_remaining(5, 5) == 0
    assert loans_remaining(9, 5) == 0
