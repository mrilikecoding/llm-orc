"""Ask v: ``export --delimiter``, through the core writer, the CLI and the README.

Checked through the command line only, so the option may be threaded through
the export module or applied in the command. A customer name with a comma in
it catches an option that only swaps characters in the finished text.
"""

from __future__ import annotations

import csv
import importlib
import os
from datetime import date
from pathlib import Path

import pytest

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_NAMES = ["Smith, Jones & Co", "Birch"]


def _store(tmp_path: Path) -> Path:
    models = importlib.import_module("billing.models")
    store = importlib.import_module("billing.store").InvoiceStore(tmp_path / "s.json")
    for number, name in zip(("INV-0001", "INV-0002"), _NAMES, strict=True):
        invoice = models.Invoice(
            number=number,
            customer=name,
            issued=date(2024, 3, 1),
            due=date(2024, 3, 31),
            region="OR",
        )
        invoice.add_item("work", 2, "10.50")
        store.add(invoice)
    return Path(store.path)


def _export(tmp_path: Path, *extra: str) -> str:
    cli = importlib.import_module("billing.cli")
    out = tmp_path / "out.csv"
    argv = ["--store", str(_store(tmp_path)), "export", str(out), *extra]
    assert cli.main(argv) == 0
    return out.read_text(encoding="utf-8")


def _rows(text: str, delimiter: str) -> list[list[str]]:
    return list(csv.reader(text.splitlines(), delimiter=delimiter))


def test_default_is_still_comma_separated(tmp_path: Path) -> None:
    rows = _rows(_export(tmp_path), ",")
    assert rows[0][:3] == ["number", "customer", "issued"]
    assert [r[1] for r in rows[1:]] == _NAMES
    assert rows[1][4] == "21.00"


def test_semicolon_separated_file_keeps_every_field(tmp_path: Path) -> None:
    text = _export(tmp_path, "--delimiter", ";")
    rows = _rows(text, ";")
    assert rows[0] == [
        "number",
        "customer",
        "issued",
        "due",
        "total",
        "paid",
        "balance",
        "status",
    ]
    assert [r[1] for r in rows[1:]] == _NAMES
    assert rows[1][4] == "21.00"
    assert all(len(r) == 8 for r in rows)


def test_the_delimiter_is_not_fixed_to_semicolons(tmp_path: Path) -> None:
    rows = _rows(_export(tmp_path, "--delimiter", "|"), "|")
    assert [r[1] for r in rows[1:]] == _NAMES


def test_the_option_comes_before_or_after_the_path(tmp_path: Path) -> None:
    cli = importlib.import_module("billing.cli")
    out = tmp_path / "out.csv"
    argv = ["--store", str(_store(tmp_path)), "export", "--delimiter", ";", str(out)]
    assert cli.main(argv) == 0
    assert [r[1] for r in _rows(out.read_text(encoding="utf-8"), ";")[1:]] == _NAMES


def test_the_readme_documents_the_option_and_keeps_its_text() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--delimiter" in readme
    for kept in ("## Command line", "export PATH", "--store invoices.json"):
        assert kept in readme


def test_other_commands_still_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("billing.cli")
    assert cli.main(["--store", str(_store(tmp_path)), "list"]) == 0
    assert "INV-0002" in capsys.readouterr().out
