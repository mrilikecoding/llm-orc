"""Ask s (seed B-bug): an invoice due today is not overdue.

The bug is one comparison in dates.is_overdue. This file checks the rule at the
function, in the overdue report, in the late fee and through the command line,
so a patch that works around it in one caller fails, and so does an edit to
the repo's own copy of the failing test.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

DUE = date(2024, 3, 10)
DAY_AFTER = date(2024, 3, 11)


def _invoice() -> Any:
    models = importlib.import_module("billing.models")
    invoice = models.Invoice(
        number="INV-0001",
        customer="Acme",
        issued=date(2024, 2, 9),
        due=DUE,
        region="OR",
    )
    invoice.add_item("work", 1, "20.00")
    return invoice


def test_is_overdue_only_after_the_due_date() -> None:
    dates = importlib.import_module("billing.dates")
    assert not dates.is_overdue(DUE, date(2024, 3, 1))
    assert not dates.is_overdue(DUE, DUE)
    assert dates.is_overdue(DUE, DAY_AFTER)
    assert dates.is_overdue(DUE, date(2024, 4, 30))


def test_the_overdue_report_leaves_out_an_invoice_due_today() -> None:
    reports = importlib.import_module("billing.reports")
    assert reports.overdue_invoices([_invoice()], DUE) == []
    assert len(reports.overdue_invoices([_invoice()], DAY_AFTER)) == 1


def test_no_late_fee_on_the_due_date_and_the_fee_starts_the_day_after() -> None:
    pricing = importlib.import_module("billing.pricing")
    assert pricing.late_fee(_invoice(), DUE) == 0
    assert pricing.late_fee(_invoice(), DAY_AFTER) == 500


def test_aging_counts_the_due_date_as_current() -> None:
    reports = importlib.import_module("billing.reports")
    assert reports.aging_buckets([_invoice()], DUE)["current"] == 2000
    assert reports.aging_buckets([_invoice()], DAY_AFTER)["1-30"] == 2000


def _overdue_output(
    tmp_path: Path, today: str, capsys: pytest.CaptureFixture[str]
) -> str:
    store_module = importlib.import_module("billing.store")
    cli = importlib.import_module("billing.cli")
    path = tmp_path / f"{today}.json"
    store_module.InvoiceStore(path).add(_invoice())
    capsys.readouterr()
    assert cli.main(["--store", str(path), "--today", today, "overdue"]) == 0
    return str(capsys.readouterr().out)


def test_the_overdue_command_follows_the_same_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "INV-0001" not in _overdue_output(tmp_path, "2024-03-10", capsys)
    assert "INV-0001" in _overdue_output(tmp_path, "2024-03-11", capsys)
