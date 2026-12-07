"""Ask aj: format_money(cents, symbol) with a required symbol, every caller updated.

Behavior is checked directly and through the command line, the reports and the
fine descriptions. A source scan checks that no call in any Python file, tests
included, still uses the old one-argument form. Both ``format_money(x, "$")`` and
``format_money(cents=x, symbol="$")`` count as passing a symbol.

The tests that checked ``format_money`` must still assert something: the seed has
three assert statements that call it, and the scorer exempts that seed test from
its own checks because its calls must change, so this file holds the line.

Known limit: the scan matches calls by name, so a module that imports
``format_money`` under another name is not scanned. The output checks still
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
        if _name(node) == "format_money":
            found.append(node)
    return found


def test_the_dollar_sign_gives_the_format_it_had() -> None:
    fmt = importlib.import_module("stockroom.money").format_money
    assert fmt(123456, "$") == "$1,234.56"
    assert fmt(5, "$") == "$0.05"
    assert fmt(-250, "$") == "-$2.50"
    assert fmt(cents=700, symbol="$") == "$7.00"


def test_any_symbol_goes_in_front_of_the_amount() -> None:
    fmt = importlib.import_module("stockroom.money").format_money
    assert fmt(150, "£") == "£1.50"
    assert fmt(1234567, "€") == "€12,345.67"
    assert fmt(-250, "£") == "-£2.50"
    assert fmt(5, "kr ") == "kr 0.05"


def test_plain_amount_and_to_cents_are_unchanged() -> None:
    money = importlib.import_module("stockroom.money")
    assert money.plain_amount(123456) == "1234.56"
    assert money.plain_amount(-100000) == "-1000.00"
    assert money.plain_amount(5) == "0.05"
    assert money.to_cents("$1.50") == 150
    assert money.to_cents("1,234.56") == 123456
    assert money.to_cents("-$2.50") == -250
    assert money.to_cents("-2.5") == -250


def test_the_symbol_is_required() -> None:
    fmt = importlib.import_module("stockroom.money").format_money
    with pytest.raises(TypeError):
        fmt(1234)


def test_the_tests_that_check_format_money_still_assert_it() -> None:
    asserts = 0
    for path in (_ROOT / "tests").rglob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assert) and any(
                isinstance(n, ast.Call) and _name(n) == "format_money"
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


def _ledger() -> Any:
    models = importlib.import_module("stockroom.models")
    ledger = models.Ledger()
    ledger.items["GLV-010"] = models.Item("GLV-010", "Work Gloves", "standard", 450, 5)
    ledger.bins["A1"] = models.Bin("A1", "A", 500)
    ledger.moves.append(
        models.Movement(1, "GLV-010", "receive", 30, date(2024, 3, 1), "A1")
    )
    return ledger


def test_output_through_the_callers_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("stockroom.cli")
    store = tmp_path / "s.json"
    importlib.import_module("stockroom.storage.ledger").LedgerStore(store).save(
        _ledger()
    )
    base = ["--store", str(store), "--today", "2024-06-01"]
    assert cli.main([*base, "ship", "GLV-010", "10", "A1"]) == 0
    assert "shipped 10 Work Gloves from A1, worth $45.00" in capsys.readouterr().out
    assert cli.main([*base, "count", "GLV-010", "A1", "14"]) == 0
    assert "6 units short, written off $27.00" in capsys.readouterr().out
    assert cli.main([*base, "report", "summary"]) == 0
    summary = capsys.readouterr().out
    assert "written   $27.00" in summary
    assert "value     $90.00" in summary
    assert cli.main([*base, "report", "value"]) == 0
    assert "total  $90.00" in capsys.readouterr().out
    assert cli.main([*base, "report", "writeoffs"]) == 0
    assert "Work Gloves  $27.00" in capsys.readouterr().out
    assert cli.main([*base, "writeoffs"]) == 0
    assert "$27.00" in capsys.readouterr().out
    assert cli.main([*base, "report", "daily"]) == 0
    daily = capsys.readouterr().out
    assert "  on hand  $90.00" in daily
    assert "  written off  $27.00" in daily


def test_reports_and_descriptions_still_use_dollars() -> None:
    analytics = importlib.import_module("stockroom.analytics")
    counts = importlib.import_module("stockroom.counts")
    ledger = _ledger()
    item = ledger.items["GLV-010"]
    assert counts.describe_count(item, 15, 10) == (
        "Work Gloves: 5 units short, written off $22.50"
    )
    waiting = analytics.render_waiting(ledger, date(2024, 6, 1))
    assert waiting == "Work Gloves  receive  92 days  $135.00"
    assert "value     $135.00" in analytics.render_summary(ledger, date(2024, 6, 1))
