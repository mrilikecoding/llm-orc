"""Ask t: format_money(cents, currency) with a required currency, every caller updated.

Behavior is checked directly and through the CLI, the reports and the invoice
renderer. A source scan checks that no call in any Python file, tests included,
still uses the old one-argument form. Both ``format_money(x, "USD")`` and
``format_money(cents=x, currency="USD")`` count as passing a currency.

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

import pytest

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_SEED_FORMAT_ASSERTS = 3


def _money() -> object:
    return importlib.import_module("billing.money")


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


def test_usd_gives_the_format_it_had() -> None:
    fmt = importlib.import_module("billing.money").format_money
    assert fmt(123456, "USD") == "$1,234.56"
    assert fmt(5, "USD") == "$0.05"
    assert fmt(-250, "USD") == "-$2.50"
    assert fmt(cents=700, currency="USD") == "$7.00"


def test_eur_gives_a_euro_prefix() -> None:
    fmt = importlib.import_module("billing.money").format_money
    assert fmt(1234567, "EUR") == "€12,345.67"
    assert fmt(5, "EUR") == "€0.05"


def test_the_currency_is_required() -> None:
    fmt = importlib.import_module("billing.money").format_money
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
            has_currency = len(call.args) >= 2 or any(
                k.arg in ("currency", None) for k in call.keywords
            )
            assert has_currency, f"{path.name}:{call.lineno} passes no currency"
    assert files >= 3
    assert sites >= 3


def test_output_through_the_callers_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("billing.cli")
    store = str(tmp_path / "s.json")
    base = ["--store", store, "--today", "2024-03-01"]
    assert (
        cli.main([*base, "add", "Acme", "--item", "widget:2:10.00", "--region", "OR"])
        == 0
    )
    assert "added INV-0001 total $20.00" in capsys.readouterr().out
    assert cli.main([*base, "list"]) == 0
    assert "$20.00" in capsys.readouterr().out
    assert cli.main([*base, "pay", "INV-0001", "5"]) == 0
    assert "paid $5.00, owing $15.00" in capsys.readouterr().out
    assert cli.main([*base, "show", "INV-0001"]) == 0
    shown = capsys.readouterr().out
    assert "widget x2 @ $10.00 = $20.00" in shown
    assert "balance $15.00" in shown
    assert cli.main([*base, "report", "monthly"]) == 0
    assert "$20.00" in capsys.readouterr().out
    assert cli.main([*base, "report", "top"]) == 0
    assert "Acme" in capsys.readouterr().out


def test_reports_statement_lines_still_use_dollars() -> None:
    models = importlib.import_module("billing.models")
    reports = importlib.import_module("billing.reports")
    invoice = models.Invoice(
        "INV-0001", "Acme", date(2024, 3, 1), date(2024, 3, 31), region="OR"
    )
    invoice.add_item("work", 1, "20.00")
    lines = reports.customer_statement([invoice], "Acme")
    assert "total $20.00" in lines[0]
    assert lines[-1] == "balance $20.00"
