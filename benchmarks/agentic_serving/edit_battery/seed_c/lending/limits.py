"""How many books a member may have out at once."""

from __future__ import annotations

from collections.abc import Iterable

from .models import Loan


def open_loan_count(loans: Iterable[Loan], member_id: str) -> int:
    return sum(1 for loan in loans if loan.member_id == member_id and loan.is_open)


def can_borrow(open_count: int, limit: int) -> bool:
    """A member may borrow while fewer than ``limit`` books are out."""
    return open_count < limit


def loans_remaining(open_count: int, limit: int) -> int:
    return max(0, limit - open_count)
