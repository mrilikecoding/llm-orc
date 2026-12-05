# mypy: ignore-errors
from __future__ import annotations

from pathlib import Path

import pytest
from billing.cli import main
from billing.store import InvoiceStore


def _run(store: Path, *args: str) -> int:
    return main(["--store", str(store), "--today", "2024-03-01", *args])


def _add(store: Path) -> None:
    code = _run(store, "add", "Acme", "--item", "widget:2:10.00", "--region", "OR")
    assert code == 0


def test_add_creates_numbered_invoices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "s.json"
    _add(store)
    _add(store)
    assert "added INV-0002 total $20.00" in capsys.readouterr().out
    assert [i.number for i in InvoiceStore(store).all()] == ["INV-0001", "INV-0002"]


def test_add_uses_terms_for_the_due_date(tmp_path: Path) -> None:
    store = tmp_path / "s.json"
    _run(store, "add", "Acme", "--item", "a:1:5", "--terms", "10")
    assert InvoiceStore(store).get("INV-0001").due.isoformat() == "2024-03-11"


def test_list_filters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "s.json"
    _add(store)
    _run(store, "add", "Birch", "--item", "a:1:5")
    capsys.readouterr()
    assert _run(store, "list", "--customer", "birch") == 0
    out = capsys.readouterr().out
    assert "INV-0002" in out
    assert "INV-0001" not in out


def test_pay_and_show(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "s.json"
    _add(store)
    assert _run(store, "pay", "INV-0001", "$5.00", "--method", "card") == 0
    assert "owing $15.00" in capsys.readouterr().out
    _run(store, "show", "INV-0001")
    assert "balance $15.00" in capsys.readouterr().out


def test_unknown_invoice_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tmp_path / "s.json", "show", "INV-0042") == 1
    assert "error" in capsys.readouterr().out


def test_overdue_lists_late_invoices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "s.json"
    _run(store, "add", "Acme", "--item", "a:1:5", "--terms", "5")
    capsys.readouterr()
    main(["--store", str(store), "--today", "2024-04-01", "overdue"])
    assert "INV-0001" in capsys.readouterr().out


def test_void_and_summary_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "s.json"
    _add(store)
    _run(store, "void", "INV-0001")
    capsys.readouterr()
    assert _run(store, "report", "summary") == 0
    assert "invoices     0" in capsys.readouterr().out
