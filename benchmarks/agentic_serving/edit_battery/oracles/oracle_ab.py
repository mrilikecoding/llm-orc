"""Ask ab: format_fine(cents, symbol) with a required symbol, every caller updated.

Behavior is checked directly and through the command line, the reports and the
fine descriptions. A source scan checks that no call in any Python file, tests
included, still uses the old one-argument form. Both ``format_fine(x, "$")`` and
``format_fine(cents=x, symbol="$")`` count as passing a symbol.

The tests that checked ``format_fine`` must still assert something: the seed has
three assert statements that call it, and the scorer exempts that seed test from
its own checks because its calls must change, so this file holds the line.

Known limit: the scan matches calls by name, so a module that imports
``format_fine`` under another name is not scanned. The output checks still
catch a caller that was missed, because it would raise TypeError.
"""

from __future__ import annotations

import ast
import importlib
import os
from datetime import date
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_SEED_FORMAT_ASSERTS = 3


def _py_files() -> list[Path]:
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
    return [
        p
        for p in _ROOT.rglob("*.py")
        if not skip.intersection(p.relative_to(_ROOT).parts)
    ]


def _name(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def _calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _name(node) == "format_fine":
            found.append(node)
    return found


def test_the_dollar_sign_gives_the_format_it_had() -> None:
    fmt = importlib.import_module("lending.money").format_fine
    assert fmt(123456, "$") == "$1,234.56"
    assert fmt(5, "$") == "$0.05"
    assert fmt(-250, "$") == "-$2.50"
    assert fmt(cents=700, symbol="$") == "$7.00"


def test_any_symbol_goes_in_front_of_the_amount() -> None:
    fmt = importlib.import_module("lending.money").format_fine
    assert fmt(150, "£") == "£1.50"
    assert fmt(1234567, "€") == "€12,345.67"
    assert fmt(-250, "£") == "-£2.50"
    assert fmt(5, "kr ") == "kr 0.05"


def test_the_symbol_is_required() -> None:
    fmt = importlib.import_module("lending.money").format_fine
    with pytest.raises(TypeError):
        fmt(1234)


def test_the_tests_that_check_format_fine_still_assert_it() -> None:
    asserts = 0
    for path in (_ROOT / "tests").rglob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assert) and any(
                isinstance(n, ast.Call) and _name(n) == "format_fine"
                for n in ast.walk(node)
            ):
                asserts += 1
    assert asserts >= _SEED_FORMAT_ASSERTS


def test_no_call_in_any_python_file_still_uses_one_argument() -> None:
    sites = 0
    files = 0
    for path in _py_files():
        calls = _calls(path)
        files += bool(calls)
        for call in calls:
            sites += 1
            has_symbol = len(call.args) >= 2 or any(
                k.arg in ("symbol", None) for k in call.keywords
            )
            assert has_symbol, f"{path.name}:{call.lineno} passes no symbol"
    assert files >= 4
    assert sites >= 5


def _library() -> Any:
    models = importlib.import_module("lending.models")
    library = models.Library()
    library.members["M001"] = models.Member("M001", "Ana Diaz")
    library.books["B001"] = models.Book(
        "B001", "Dune", "Frank Herbert", "scifi", 1965, 1500
    )
    library.loans.append(
        models.Loan(1, "B001", "M001", date(2024, 3, 1), date(2024, 3, 22))
    )
    return library


def test_output_through_the_callers_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("lending.cli")
    store = tmp_path / "s.json"
    importlib.import_module("lending.storage.library").LibraryStore(store).save(
        _library()
    )
    base = ["--store", str(store), "--today", "2024-04-01"]
    assert cli.main([*base, "fines"]) == 0
    assert "$2.50" in capsys.readouterr().out
    assert cli.main([*base, "overdue"]) == 0
    assert "Dune  Ana Diaz  10 days  $2.50" in capsys.readouterr().out
    assert cli.main([*base, "report", "summary"]) == 0
    summary = capsys.readouterr().out
    assert "fines    $2.50" in summary
    assert "value    $15.00" in summary
    assert cli.main([*base, "report", "owing"]) == 0
    assert "Ana Diaz  $2.50" in capsys.readouterr().out
    assert cli.main([*base, "return", "B001"]) == 0
    assert "returned Dune, fine $2.50" in capsys.readouterr().out


def test_fine_descriptions_still_use_dollars() -> None:
    fines = importlib.import_module("lending.fines")
    library = _library()
    loan = library.loans[0]
    member = library.members["M001"]
    book = library.books["B001"]
    text = fines.describe_fine(loan, member, book, date(2024, 4, 1))
    assert text == "Dune: 10 days late, fine $2.50"
