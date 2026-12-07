"""The library as one JSON file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..dates import format_date, parse_date
from ..models import Book, Hold, Library, Loan, Member
from ..validation import validate_book, validate_member
from .files import read_json, write_json


def library_to_dict(library: Library) -> dict[str, Any]:
    return {
        "books": [
            {
                "book_id": b.book_id,
                "title": b.title,
                "author": b.author,
                "genre": b.genre,
                "year": b.year,
                "price_cents": b.price_cents,
                "tags": list(b.tags),
            }
            for b in library.books.values()
        ],
        "members": [
            {
                "member_id": m.member_id,
                "name": m.name,
                "kind": m.kind,
                "joined": format_date(m.joined),
                "active": m.active,
            }
            for m in library.members.values()
        ],
        "loans": [
            {
                "loan_id": loan.loan_id,
                "book_id": loan.book_id,
                "member_id": loan.member_id,
                "borrowed": format_date(loan.borrowed),
                "due": format_date(loan.due),
                "returned": format_date(loan.returned) if loan.returned else None,
                "renewals": loan.renewals,
            }
            for loan in library.loans
        ],
        "holds": [
            {
                "book_id": h.book_id,
                "member_id": h.member_id,
                "placed": format_date(h.placed),
            }
            for h in library.holds
        ],
    }


def library_from_dict(data: dict[str, Any]) -> Library:
    library = Library()
    for row in data.get("books", []):
        library.books[row["book_id"]] = Book(**row)
    for row in data.get("members", []):
        library.members[row["member_id"]] = Member(
            member_id=row["member_id"],
            name=row["name"],
            kind=row["kind"],
            joined=parse_date(row["joined"]),
            active=row["active"],
        )
    for row in data.get("loans", []):
        library.loans.append(
            Loan(
                loan_id=row["loan_id"],
                book_id=row["book_id"],
                member_id=row["member_id"],
                borrowed=parse_date(row["borrowed"]),
                due=parse_date(row["due"]),
                returned=parse_date(row["returned"]) if row["returned"] else None,
                renewals=row["renewals"],
            )
        )
    for row in data.get("holds", []):
        library.holds.append(
            Hold(row["book_id"], row["member_id"], parse_date(row["placed"]))
        )
    return library


class LibraryStore:
    """Loads and saves a whole library; a missing file is an empty library."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> Library:
        return library_from_dict(read_json(self.path, {}))

    def save(self, library: Library) -> None:
        write_json(self.path, library_to_dict(library))

    def add_book(self, library: Library, book: Book) -> None:
        validate_book(book)
        if book.book_id in library.books:
            raise ValueError(f"duplicate book id: {book.book_id}")
        library.books[book.book_id] = book

    def add_member(self, library: Library, member: Member) -> None:
        validate_member(member)
        if member.member_id in library.members:
            raise ValueError(f"duplicate member id: {member.member_id}")
        library.members[member.member_id] = member
