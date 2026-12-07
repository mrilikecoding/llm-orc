"""Borrowing, returning and renewing books, and the hold queue."""

from __future__ import annotations

from datetime import date

from .dates import add_days
from .errors import (
    AlreadyOnLoanError,
    LimitReachedError,
    NotFoundError,
    NotOnLoanError,
    RenewalLimitError,
)
from .inventory import is_on_loan, open_loan_for_book
from .limits import can_borrow, open_loan_count
from .models import Hold, Library, Loan
from .policy import loan_days_for, max_loans, max_renewals, renewal_days


def checkout(library: Library, book_id: str, member_id: str, today: date) -> Loan:
    """Lend a book to a member. Raises on a missing record, a book that is
    already out, or a member who is at the limit."""
    if book_id not in library.books:
        raise NotFoundError(f"no such book: {book_id}")
    if member_id not in library.members:
        raise NotFoundError(f"no such member: {member_id}")
    if is_on_loan(library.loans, book_id):
        raise AlreadyOnLoanError(f"{book_id} is already on loan")
    if not can_borrow(open_loan_count(library.loans, member_id), max_loans()):
        raise LimitReachedError(f"{member_id} has reached the limit of {max_loans()}")
    member = library.members[member_id]
    loan = Loan(
        loan_id=library.next_loan_id(),
        book_id=book_id,
        member_id=member_id,
        borrowed=today,
        due=add_days(today, loan_days_for(member.kind)),
    )
    library.loans.append(loan)
    _fill_hold(library, book_id, member_id)
    return loan


def _fill_hold(library: Library, book_id: str, member_id: str) -> None:
    library.holds = [
        h
        for h in library.holds
        if not (h.book_id == book_id and h.member_id == member_id)
    ]


def return_book(library: Library, book_id: str, today: date) -> Loan:
    loan = open_loan_for_book(library.loans, book_id)
    if loan is None:
        raise NotOnLoanError(f"{book_id} is not on loan")
    loan.returned = today
    return loan


def renew(library: Library, book_id: str) -> Loan:
    """Extend an open loan by the renewal period, up to the renewal limit."""
    loan = open_loan_for_book(library.loans, book_id)
    if loan is None:
        raise NotOnLoanError(f"{book_id} is not on loan")
    if loan.renewals >= max_renewals():
        raise RenewalLimitError(f"{book_id} has been renewed {loan.renewals} times")
    if any(h.book_id == book_id for h in library.holds):
        raise RenewalLimitError(f"{book_id} has a hold on it")
    loan.due = add_days(loan.due, renewal_days())
    loan.renewals += 1
    return loan


def place_hold(library: Library, book_id: str, member_id: str, today: date) -> Hold:
    if book_id not in library.books:
        raise NotFoundError(f"no such book: {book_id}")
    if member_id not in library.members:
        raise NotFoundError(f"no such member: {member_id}")
    for hold in library.holds:
        if hold.book_id == book_id and hold.member_id == member_id:
            return hold
    hold = Hold(book_id=book_id, member_id=member_id, placed=today)
    library.holds.append(hold)
    return hold


def hold_queue(library: Library, book_id: str) -> list[Hold]:
    """Holds on a book, oldest first."""
    return sorted(
        (h for h in library.holds if h.book_id == book_id), key=lambda h: h.placed
    )


def next_in_queue(library: Library, book_id: str) -> str | None:
    queue = hold_queue(library, book_id)
    return queue[0].member_id if queue else None
