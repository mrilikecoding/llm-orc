"""Records: books, members, loans and holds, and the library that holds them."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class Book:
    book_id: str
    title: str
    author: str
    genre: str
    year: int
    price_cents: int
    tags: list[str] = field(default_factory=list)


@dataclass
class Member:
    member_id: str
    name: str
    kind: str = "adult"
    joined: date = date(2020, 1, 1)
    active: bool = True


@dataclass
class Loan:
    loan_id: int
    book_id: str
    member_id: str
    borrowed: date
    due: date
    returned: date | None = None
    renewals: int = 0

    @property
    def is_open(self) -> bool:
        return self.returned is None


@dataclass
class Hold:
    book_id: str
    member_id: str
    placed: date


@dataclass
class Library:
    books: dict[str, Book] = field(default_factory=dict)
    members: dict[str, Member] = field(default_factory=dict)
    loans: list[Loan] = field(default_factory=list)
    holds: list[Hold] = field(default_factory=list)

    def book(self, book_id: str) -> Book:
        return self.books[book_id]

    def member(self, member_id: str) -> Member:
        return self.members[member_id]

    def next_loan_id(self) -> int:
        return max((loan.loan_id for loan in self.loans), default=0) + 1
