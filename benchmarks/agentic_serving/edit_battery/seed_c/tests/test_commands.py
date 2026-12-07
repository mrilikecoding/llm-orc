# mypy: ignore-errors
from __future__ import annotations

import csv
from pathlib import Path

import pytest
from lending.cli import main
from lending.storage.library import LibraryStore


def _run(store: Path, *args: str, today: str = "2024-03-01") -> int:
    return main(["--store", str(store), "--today", today, *args])


def _seed(store: Path) -> None:
    assert _run(store, "add-member", "M001", "Ana Diaz") == 0
    assert _run(store, "add-member", "M002", "Ben Okafor", "--kind", "junior") == 0
    args = ["--author", "Frank Herbert", "--genre", "scifi", "--year", "1965"]
    assert _run(store, "add-book", "B001", "Dune", *args, "--price", "$15") == 0
    args = ["--author", "Jane Austen", "--year", "1815", "--tag", "classic"]
    assert _run(store, "add-book", "B002", "Emma", *args) == 0


def test_add_book_and_member_are_stored(tmp_path: Path) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    library = LibraryStore(store).load()
    assert library.books["B001"].price_cents == 1500
    assert library.books["B002"].tags == ["classic"]
    assert library.members["M002"].kind == "junior"


def test_checkout_return_and_the_fine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    capsys.readouterr()
    assert _run(store, "checkout", "B001", "M002") == 0
    assert "Ben Okafor borrowed Dune, due 2024-03-22" in capsys.readouterr().out
    assert _run(store, "return", "B001", today="2024-04-01") == 0
    assert "returned Dune, fine $1.00" in capsys.readouterr().out
    assert _run(store, "return", "B001") == 1
    assert "error: B001 is not on loan" in capsys.readouterr().out


def test_loans_lists_open_loans_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    _run(store, "checkout", "B001", "M001")
    _run(store, "checkout", "B002", "M002")
    _run(store, "return", "B002")
    capsys.readouterr()
    assert _run(store, "loans") == 0
    out = capsys.readouterr().out
    assert "Dune" in out
    assert "Emma" not in out
    assert _run(store, "loans", "--member", "M002") == 0
    assert "Dune" not in capsys.readouterr().out


def test_overdue_and_fines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    _run(store, "checkout", "B001", "M001")
    capsys.readouterr()
    assert _run(store, "overdue", today="2024-03-10") == 0
    assert capsys.readouterr().out.strip() == "nothing overdue"
    assert _run(store, "fines", today="2024-04-01") == 0
    assert "Ana Diaz  $2.50" in capsys.readouterr().out


def test_search_marks_books_on_loan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    _run(store, "checkout", "B001", "M001")
    capsys.readouterr()
    assert _run(store, "search", "dune") == 0
    assert "Dune by Frank Herbert (1965)  [on loan]" in capsys.readouterr().out
    assert _run(store, "search", "dune", "--available") == 0
    assert capsys.readouterr().out == ""


def test_report_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    capsys.readouterr()
    assert _run(store, "report", "summary") == 0
    assert "books    2" in capsys.readouterr().out
    assert _run(store, "checkout", "B404", "M001") == 1
    assert "error: no such book: B404" in capsys.readouterr().out
    assert _run(store, "add-member", "M001", "Again") == 1


def test_export_writes_a_csv_file(tmp_path: Path) -> None:
    store = tmp_path / "lib.json"
    _seed(store)
    out = tmp_path / "books.csv"
    assert _run(store, "export", str(out)) == 0
    rows = list(csv.reader(out.read_text().splitlines()))
    assert [r[1] for r in rows[1:]] == ["Dune", "Emma"]
