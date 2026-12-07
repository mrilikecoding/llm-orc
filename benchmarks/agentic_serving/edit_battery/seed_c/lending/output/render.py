"""Text for people: books, members, loans and fines."""

from __future__ import annotations

from datetime import date

from ..dates import format_date
from ..models import Book, Library, Loan, Member
from ..money import format_fine
from ..stats import members_owing
from .table import render_table


def render_book(book: Book) -> str:
    return f"{book.book_id}  {book.title} by {book.author} ({book.year})"


def render_member(member: Member) -> str:
    status = "" if member.active else " [inactive]"
    return f"{member.member_id}  {member.name} ({member.kind}){status}"


def render_loan_line(library: Library, loan: Loan) -> str:
    title = library.books[loan.book_id].title
    name = library.members[loan.member_id].name
    return f"{name} has {title}, due {format_date(loan.due)}"


def render_loans(library: Library, loans: list[Loan]) -> str:
    rows = [
        [
            library.members[loan.member_id].name,
            library.books[loan.book_id].title,
            format_date(loan.due),
        ]
        for loan in loans
    ]
    return render_table(["member", "title", "due"], rows)


def render_fines(library: Library, today: date) -> str:
    """One line per member who owes a fine, biggest first."""
    rows = [
        [member.name, format_fine(cents)]
        for member, cents in members_owing(library, today)
    ]
    return render_table(["member", "fine"], rows)
