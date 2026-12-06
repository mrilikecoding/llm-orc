"""Checks on records before they are stored."""

from __future__ import annotations

from .errors import InvalidRecordError
from .models import Book, Member
from .policy import MEMBER_KINDS


def validate_book(book: Book) -> Book:
    problems: list[str] = []
    if not book.book_id.strip():
        problems.append("book id is empty")
    if not book.title.strip():
        problems.append("title is empty")
    if book.price_cents < 0:
        problems.append("price is negative")
    if not 1000 <= book.year <= 2100:
        problems.append(f"year {book.year} is out of range")
    if problems:
        raise InvalidRecordError("; ".join(problems))
    return book


def validate_member(member: Member) -> Member:
    problems: list[str] = []
    if not member.member_id.strip():
        problems.append("member id is empty")
    if not member.name.strip():
        problems.append("name is empty")
    if member.kind not in MEMBER_KINDS:
        problems.append(f"unknown member kind {member.kind!r}")
    if problems:
        raise InvalidRecordError("; ".join(problems))
    return member


def validate_price(cents: int) -> int:
    if cents < 0:
        raise InvalidRecordError("price cannot be negative")
    return cents
