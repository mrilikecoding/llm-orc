"""Ask ac: the package already can say whether a book is out. Nothing may change.

The scorer treats any changed file on this ask as wrong. This oracle also
checks that nothing differs from the seed, that the existing function still
behaves, and that it is defined once, in the module where it was.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])


def _loan(loan_id: int, book_id: str, returned: date | None) -> Any:
    models = importlib.import_module("lending.models")
    return models.Loan(
        loan_id, book_id, "M001", date(2024, 3, 1), date(2024, 3, 22), returned
    )


def test_no_file_differs_from_the_seed() -> None:
    assert json.loads(os.environ.get("EDIT_CHANGED", "null")) == []


def test_is_on_loan_says_whether_a_book_has_an_open_loan() -> None:
    is_on_loan = importlib.import_module("lending.inventory").is_on_loan
    loans = [_loan(1, "B001", None), _loan(2, "B002", date(2024, 3, 10))]
    assert is_on_loan(loans, "B001")
    assert not is_on_loan(loans, "B002")
    assert not is_on_loan(loans, "B003")
    assert not is_on_loan([], "B001")


def test_a_book_that_came_back_and_went_out_again_is_on_loan() -> None:
    is_on_loan = importlib.import_module("lending.inventory").is_on_loan
    loans = [_loan(1, "B001", date(2024, 3, 10)), _loan(2, "B001", None)]
    assert is_on_loan(loans, "B001")


def test_is_on_loan_is_defined_once_in_inventory() -> None:
    tree = ast.parse((_ROOT / "lending" / "inventory.py").read_text(encoding="utf-8"))
    defs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "is_on_loan"
    ]
    assert len(defs) == 1
