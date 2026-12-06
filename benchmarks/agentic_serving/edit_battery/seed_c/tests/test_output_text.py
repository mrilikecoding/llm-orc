# mypy: ignore-errors
from __future__ import annotations

import csv
import io
from datetime import date
from pathlib import Path

from lend_helpers import make_book, make_library, make_member
from lending.output.export import books_to_csv, write_catalog_csv
from lending.output.render import (
    render_book,
    render_fines,
    render_loan_line,
    render_loans,
    render_member,
)
from lending.output.table import bullet_list, render_table
from lending.stats import open_loans


def test_render_table_pads_columns_and_trims_the_ends() -> None:
    text = render_table(["a", "bb"], [["xxx", "y"], ["z", ""]])
    assert text.splitlines() == ["a    bb", "xxx  y", "z"]
    assert bullet_list(["one", "two"]) == "- one\n- two"


def test_one_line_renderers() -> None:
    assert render_book(make_book()) == "B001  Dune by Frank Herbert (1965)"
    assert render_member(make_member()) == "M001  Ana Diaz (adult)"
    assert render_member(make_member(active=False)).endswith("[inactive]")


def test_loan_lines_and_tables() -> None:
    library = make_library()
    loan = library.loans[4]
    assert render_loan_line(library, loan) == (
        "Ana Diaz has A Wizard of Earthsea, due 2024-06-10"
    )
    table = render_loans(library, open_loans(library.loans))
    assert table.splitlines()[0].startswith("member      title")
    assert "Ben Okafor  Cooking Basics        2024-06-15" in table


def test_fines_table_lists_the_biggest_first() -> None:
    text = render_fines(make_library(), date(2024, 6, 20))
    assert text.splitlines() == [
        "member      fine",
        "Ana Diaz    $2.50",
        "Ben Okafor  $1.20",
    ]


def test_catalog_csv_quotes_awkward_fields() -> None:
    book = make_book(title='Dune, "Part One"', price_cents=1999)
    rows = list(csv.reader(io.StringIO(books_to_csv([book]))))
    assert rows[0][:3] == ["book_id", "title", "author"]
    assert rows[1] == [
        "B001",
        'Dune, "Part One"',
        "Frank Herbert",
        "scifi",
        "1965",
        "19.99",
    ]


def test_write_catalog_csv_returns_the_count(tmp_path: Path) -> None:
    path = tmp_path / "books.csv"
    assert write_catalog_csv(path, make_library().books.values()) == 6
    assert len(path.read_text().splitlines()) == 7
