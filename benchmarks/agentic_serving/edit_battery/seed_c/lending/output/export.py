"""CSV export of the catalog."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from pathlib import Path

from ..models import Book
from ..money import plain_amount

CSV_HEADER = ["book_id", "title", "author", "genre", "year", "price"]


def book_row(book: Book) -> list[str]:
    return [
        book.book_id,
        book.title,
        book.author,
        book.genre,
        str(book.year),
        plain_amount(book.price_cents),
    ]


def books_to_csv(books: Iterable[Book]) -> str:
    """One header row, then one row per book, as CSV text."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    for book in books:
        writer.writerow(book_row(book))
    return buffer.getvalue()


def write_catalog_csv(path: str | Path, books: Iterable[Book]) -> int:
    """Write the CSV file and return the number of books written."""
    items = list(books)
    Path(path).write_text(books_to_csv(items), encoding="utf-8")
    return len(items)
