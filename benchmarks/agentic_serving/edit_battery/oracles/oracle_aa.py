"""Ask aa (seed C-bug): a member at the limit cannot borrow another book.

The bug is one comparison in limits.can_borrow. This file checks the rule at
the function, through checkout and through the command line, so a patch that
works around it in one caller fails, and so does an edit to the repo's own
copy of the failing test or to the limit in the policy file.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

TODAY = date(2024, 6, 1)


def _library(open_loans: int) -> Any:
    models = importlib.import_module("lending.models")
    library = models.Library()
    library.members["M001"] = models.Member("M001", "Ana Diaz")
    for number in range(1, 9):
        book_id = f"B{number:03d}"
        library.books[book_id] = models.Book(
            book_id, f"Title {number}", "Au Thor", "misc", 2000, 1000
        )
    for number in range(1, open_loans + 1):
        library.loans.append(
            models.Loan(number, f"B{number:03d}", "M001", date(2024, 5, 20), TODAY)
        )
    return library


def test_can_borrow_is_true_only_below_the_limit() -> None:
    can_borrow = importlib.import_module("lending.limits").can_borrow
    assert can_borrow(0, 5)
    assert can_borrow(4, 5)
    assert not can_borrow(5, 5)
    assert not can_borrow(6, 5)
    assert can_borrow(0, 1)
    assert not can_borrow(1, 1)


def test_the_limit_in_the_policy_file_is_still_five() -> None:
    assert importlib.import_module("lending.policy").max_loans() == 5


def test_loans_remaining_is_unchanged() -> None:
    remaining = importlib.import_module("lending.limits").loans_remaining
    assert [remaining(n, 5) for n in (0, 2, 4, 5, 9)] == [5, 3, 1, 0, 0]


def test_checkout_stops_a_member_who_has_five_books_out() -> None:
    circulation = importlib.import_module("lending.circulation")
    errors = importlib.import_module("lending.errors")
    library = _library(5)
    with pytest.raises(errors.LimitReachedError):
        circulation.checkout(library, "B006", "M001", TODAY)
    assert len(library.loans) == 5


def test_checkout_lets_a_member_with_four_books_borrow_a_fifth() -> None:
    circulation = importlib.import_module("lending.circulation")
    errors = importlib.import_module("lending.errors")
    library = _library(4)
    assert circulation.checkout(library, "B005", "M001", TODAY).book_id == "B005"
    with pytest.raises(errors.LimitReachedError):
        circulation.checkout(library, "B006", "M001", TODAY)


def _store(tmp_path: Path, open_loans: int) -> Path:
    path = tmp_path / f"lib-{open_loans}.json"
    importlib.import_module("lending.storage.library").LibraryStore(path).save(
        _library(open_loans)
    )
    return path


def test_the_checkout_command_follows_the_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("lending.cli")
    full = ["--today", "2024-06-01", "checkout", "B006", "M001"]
    full_store = _store(tmp_path, 5)
    assert cli.main(["--store", str(full_store), *full]) == 1
    capsys.readouterr()
    saved = importlib.import_module("lending.storage.library").LibraryStore(full_store)
    assert len(saved.load().loans) == 5
    assert cli.main(["--store", str(_store(tmp_path, 4)), *full]) == 0
    assert "Ana Diaz borrowed Title 6" in capsys.readouterr().out
