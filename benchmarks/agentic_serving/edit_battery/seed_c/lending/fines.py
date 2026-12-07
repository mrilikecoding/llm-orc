"""What a late loan costs. Amounts are whole cents."""

from __future__ import annotations

from datetime import date

from .dates import days_between
from .models import Book, Loan, Member
from .money import format_fine
from .policy import fine_rate_for


def days_late(loan: Loan, today: date) -> int:
    """Days past the due date: up to the return date, or today if still out."""
    end = loan.returned or today
    return max(0, days_between(loan.due, end))


def daily_rate(member: Member) -> int:
    return fine_rate_for(member.kind)


def loan_fine(loan: Loan, member: Member, today: date) -> int:
    """The fine for one loan: days late times the member's daily rate."""
    return days_late(loan, today) * daily_rate(member)


def describe_fine(loan: Loan, member: Member, book: Book, today: date) -> str:
    late = days_late(loan, today)
    if late == 0:
        return f"{book.title}: no fine"
    amount = format_fine(loan_fine(loan, member, today))
    return f"{book.title}: {late} days late, fine {amount}"
