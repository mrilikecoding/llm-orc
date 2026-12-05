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
# the name holds a comma, a semicolon and a bar, so whichever delimiter is
# chosen, a field that is not quoted splits into too many columns
_NAMES = ["Smith, Jones; Co | Ltd", "Birch"]
_README_LINES = (
    "# billing",
    "A small invoicing toolkit. Invoices are stored in one JSON file; amounts are",
    "whole cents inside the code and dollars on screen.",
    "## Money, tax and discounts",
    "- Tax rates are per region and live in `billing/rates.json`. A region that is",
    "  not listed uses the `default` rate.",
    "- Tax is worked out per taxable line item and the lines are added up. Discounts",
    "  do not reduce tax.",
    "- Discount codes are percentage or fixed amounts (`WELCOME10`, `FLAT5`, ...).",
    "  A discount never takes an invoice below zero.",
    "- An invoice is overdue the day after its due date. Overdue invoices get a late",
    "  fee of 1.5% of the balance, at least $5.",
    "- Voided invoices do not count towards any report.",
    "## Command line",
    "```sh",
    "python -m billing.cli --store invoices.json <command>",
    "```",
    "The store defaults to `$BILLING_STORE`, then `invoices.json`. `--today DATE`",
    "makes every command behave as if it were that date.",
    "| Command | What it does |",
    "|---------|--------------|",
    "| `add CUSTOMER --item DESC:QTY:PRICE ...` | create an invoice "
    "(`--terms`, `--issued`, `--region`, `--discount`) |",
    "| `list` | list invoices (`--customer NAME`, `--unpaid`) |",
    "| `show NUMBER` | print one invoice with its totals |",
    "| `pay NUMBER AMOUNT` | record a payment (`--method`) |",
    "| `void NUMBER` | void an invoice |",
    "| `overdue` | list overdue invoices with their balance |",
    "| `report KIND` | `summary`, `monthly`, `quarterly`, `aging` or `top` |",
    "## Layout",
    "- `billing/money.py`, `dates.py`: amounts and date helpers",
    "- `billing/models.py`: `Invoice`, `LineItem`, `Payment`",
    "- `billing/tax.py`, `discounts.py`, `pricing.py`: what an invoice costs",
    "- `billing/store.py`: JSON storage",
    "- `billing/reports.py`: all reports",
    "## Tests",
    "```sh",
    "python -m pytest",
    "```",
)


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
    assert all(len(r) == 8 for r in rows)


def test_the_option_comes_before_or_after_the_path(tmp_path: Path) -> None:
    cli = importlib.import_module("billing.cli")
    out = tmp_path / "out.csv"
    argv = ["--store", str(_store(tmp_path)), "export", "--delimiter", ";", str(out)]
    assert cli.main(argv) == 0
    assert [r[1] for r in _rows(out.read_text(encoding="utf-8"), ";")[1:]] == _NAMES


def test_the_readme_documents_the_option_and_keeps_its_other_lines() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--delimiter" in readme
    lines = {line.rstrip() for line in readme.splitlines()}
    missing = [line for line in _README_LINES if line.rstrip() not in lines]
    assert not missing, missing


def test_other_commands_still_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("billing.cli")
    assert cli.main(["--store", str(_store(tmp_path)), "list"]) == 0
    assert "INV-0002" in capsys.readouterr().out
