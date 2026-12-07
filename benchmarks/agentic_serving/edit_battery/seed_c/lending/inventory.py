"""Which books are out, and who has them."""

from __future__ import annotations

from collections.abc import Iterable

from .models import Library, Loan


def open_loan_for_book(loans: Iterable[Loan], book_id: str) -> Loan | None:
    """The open loan for a book, or None when it is on the shelf."""
    for loan in loans:
        if loan.book_id == book_id and loan.is_open:
            return loan
    return None


def is_on_loan(loans: Iterable[Loan], book_id: str) -> bool:
    """True while the book has an open loan."""
    return open_loan_for_book(loans, book_id) is not None


def borrower_of(library: Library, book_id: str) -> str | None:
    loan = open_loan_for_book(library.loans, book_id)
    return loan.member_id if loan else None


def available_book_ids(library: Library) -> list[str]:
    return sorted(b for b in library.books if not is_on_loan(library.loans, b))


def on_loan_book_ids(library: Library) -> list[str]:
    return sorted(b for b in library.books if is_on_loan(library.loans, b))


def shelf_count(library: Library) -> int:
    return len(available_book_ids(library))
