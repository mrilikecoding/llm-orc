# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from lend_helpers import make_book, make_library, make_loan, make_member
from lending import circulation
from lending.errors import (
    AlreadyOnLoanError,
    LimitReachedError,
    NotFoundError,
    NotOnLoanError,
    RenewalLimitError,
)
from lending.inventory import (
    available_book_ids,
    borrower_of,
    is_on_loan,
    open_loan_for_book,
    shelf_count,
)
from lending.models import Library

TODAY = date(2024, 6, 1)


def _empty(books: int = 1) -> Library:
    library = Library()
    for number in range(1, books + 1):
        book = make_book(f"B{number:03d}", f"Title {number}")
        library.books[book.book_id] = book
    library.members["M001"] = make_member()
    library.members["M002"] = make_member("M002", "Ben Okafor", "junior")
    return library


def test_checkout_sets_the_due_date_from_the_member_kind() -> None:
    library = _empty()
    loan = circulation.checkout(library, "B001", "M001", TODAY)
    assert loan.due == date(2024, 6, 22)
    assert library.loans == [loan]
    other = _empty()
    other.members["M003"] = make_member("M003", "Cara Lind", "senior")
    assert circulation.checkout(other, "B001", "M003", TODAY).due == date(2024, 6, 29)


def test_checkout_rejects_missing_records_and_books_that_are_out() -> None:
    library = _empty()
    with pytest.raises(NotFoundError):
        circulation.checkout(library, "B999", "M001", TODAY)
    with pytest.raises(NotFoundError):
        circulation.checkout(library, "B001", "M999", TODAY)
    circulation.checkout(library, "B001", "M001", TODAY)
    with pytest.raises(AlreadyOnLoanError):
        circulation.checkout(library, "B001", "M002", TODAY)


def test_a_member_far_over_the_limit_cannot_borrow_another_book() -> None:
    library = _empty(books=9)
    for number in range(1, 9):
        library.loans.append(make_loan(number, f"B{number:03d}", "M001"))
    with pytest.raises(LimitReachedError):
        circulation.checkout(library, "B009", "M001", TODAY)
    assert circulation.checkout(library, "B009", "M002", TODAY).member_id == "M002"


def test_return_closes_the_loan_and_frees_the_book() -> None:
    library = _empty()
    circulation.checkout(library, "B001", "M001", TODAY)
    loan = circulation.return_book(library, "B001", date(2024, 6, 5))
    assert loan.returned == date(2024, 6, 5)
    assert not is_on_loan(library.loans, "B001")
    with pytest.raises(NotOnLoanError):
        circulation.return_book(library, "B001", TODAY)


def test_renew_extends_the_due_date_until_the_limit() -> None:
    library = _empty()
    circulation.checkout(library, "B001", "M001", TODAY)
    assert circulation.renew(library, "B001").due == date(2024, 7, 6)
    circulation.renew(library, "B001")
    with pytest.raises(RenewalLimitError):
        circulation.renew(library, "B001")
    with pytest.raises(NotOnLoanError):
        circulation.renew(library, "B404")


def test_a_book_with_a_hold_cannot_be_renewed() -> None:
    library = _empty()
    circulation.checkout(library, "B001", "M001", TODAY)
    circulation.place_hold(library, "B001", "M002", TODAY)
    with pytest.raises(RenewalLimitError):
        circulation.renew(library, "B001")


def test_holds_queue_oldest_first_and_checkout_fills_the_hold() -> None:
    library = _empty()
    circulation.place_hold(library, "B001", "M002", date(2024, 5, 2))
    circulation.place_hold(library, "B001", "M001", date(2024, 5, 1))
    assert circulation.place_hold(library, "B001", "M001", TODAY).placed == date(
        2024, 5, 1
    )
    assert circulation.next_in_queue(library, "B001") == "M001"
    circulation.checkout(library, "B001", "M001", TODAY)
    assert [h.member_id for h in library.holds] == ["M002"]


def test_inventory_views() -> None:
    library = make_library()
    assert borrower_of(library, "B005") == "M001"
    assert borrower_of(library, "B001") is None
    assert open_loan_for_book(library.loans, "B006").loan_id == 6
    assert available_book_ids(library) == ["B001", "B002", "B003", "B004"]
    assert shelf_count(library) == 4
