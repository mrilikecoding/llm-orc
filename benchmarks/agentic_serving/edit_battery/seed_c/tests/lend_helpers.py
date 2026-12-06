# mypy: ignore-errors
"""Builders shared by the test files."""

from __future__ import annotations

from datetime import date, timedelta

from lending.models import Book, Library, Loan, Member


def make_book(
    book_id: str = "B001",
    title: str = "Dune",
    author: str = "Frank Herbert",
    genre: str = "scifi",
    year: int = 1965,
    price_cents: int = 1500,
    tags: list[str] | None = None,
) -> Book:
    return Book(book_id, title, author, genre, year, price_cents, tags or [])


def make_member(
    member_id: str = "M001",
    name: str = "Ana Diaz",
    kind: str = "adult",
    joined: date = date(2023, 1, 1),
    active: bool = True,
) -> Member:
    return Member(member_id, name, kind, joined, active)


def make_loan(
    loan_id: int = 1,
    book_id: str = "B001",
    member_id: str = "M001",
    borrowed: date = date(2024, 3, 1),
    days: int = 21,
    returned: date | None = None,
    renewals: int = 0,
) -> Loan:
    return Loan(
        loan_id=loan_id,
        book_id=book_id,
        member_id=member_id,
        borrowed=borrowed,
        due=borrowed + timedelta(days=days),
        returned=returned,
        renewals=renewals,
    )


def make_library() -> Library:
    """Six books, four members, five returned loans and two still out."""
    library = Library()
    for book in (
        make_book(tags=["classic"]),
        make_book("B002", "The Hobbit", "J. R. R. Tolkien", "fantasy", 1937, 1200),
        make_book("B003", "Emma", "Jane Austen", "fiction", 1815, 900, ["classic"]),
        make_book("B004", "Neuromancer", "William Gibson", "scifi", 1984, 1100),
        make_book(
            "B005", "A Wizard of Earthsea", "Ursula Le Guin", "fantasy", 1968, 1000
        ),
        make_book("B006", "Cooking Basics", "Sam Rowe", "cooking", 2015, 2500),
    ):
        library.books[book.book_id] = book
    for member in (
        make_member(),
        make_member("M002", "Ben Okafor", "junior", date(2023, 6, 1)),
        make_member("M003", "Cara Lind", "senior", date(2024, 3, 5)),
        make_member("M004", "Dev Rao", "adult", date(2022, 2, 2), active=False),
    ):
        library.members[member.member_id] = member
    library.loans.extend(
        [
            make_loan(1, "B001", "M001", date(2024, 3, 2), 21, date(2024, 3, 15)),
            make_loan(2, "B002", "M002", date(2024, 3, 10), 21, date(2024, 3, 20)),
            make_loan(3, "B003", "M001", date(2024, 4, 2), 21, date(2024, 4, 10)),
            make_loan(4, "B004", "M003", date(2024, 4, 20), 28, date(2024, 4, 28)),
            make_loan(5, "B005", "M001", date(2024, 5, 20), 21),
            make_loan(6, "B006", "M002", date(2024, 5, 25), 21),
            make_loan(7, "B002", "M002", date(2024, 4, 1), 21, date(2024, 4, 29)),
        ]
    )
    return library
