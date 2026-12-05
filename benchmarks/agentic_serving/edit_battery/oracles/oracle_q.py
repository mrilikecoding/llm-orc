"""Ask q: reports.collection_rate(invoices), built on total_paid and total_billed."""

from __future__ import annotations

import importlib
from datetime import date
from typing import Any

import pytest


def _reports() -> Any:
    return importlib.import_module("billing.reports")


def _invoice(number: str, price: str, paid: int) -> Any:
    models = importlib.import_module("billing.models")
    invoice = models.Invoice(
        number=number,
        customer="Acme",
        issued=date(2024, 3, 1),
        due=date(2024, 3, 31),
        region="OR",
    )
    invoice.add_item("work", 1, price)
    if paid:
        invoice.add_payment(paid, date(2024, 3, 5))
    return invoice


def _books() -> list[Any]:
    voided = _invoice("INV-0003", "99.99", 0)
    voided.void()
    return [
        _invoice("INV-0001", "100.00", 4000),
        _invoice("INV-0002", "50.00", 5000),
        voided,
    ]


def test_rate_is_paid_over_billed_and_void_invoices_are_left_out() -> None:
    rate = _reports().collection_rate(_books())
    assert isinstance(rate, float)
    assert rate == pytest.approx(0.6)


def test_a_fully_paid_set_is_one_and_an_unpaid_set_is_zero() -> None:
    reports = _reports()
    assert reports.collection_rate([_invoice("INV-0001", "10.00", 1000)]) == 1.0
    assert reports.collection_rate([_invoice("INV-0001", "10.00", 0)]) == 0.0


def test_nothing_billed_gives_zero_not_an_error() -> None:
    reports = _reports()
    voided = _invoice("INV-0001", "10.00", 0)
    voided.void()
    assert reports.collection_rate([]) == 0.0
    assert reports.collection_rate([voided]) == 0.0


def test_the_ratio_is_not_rounded() -> None:
    books = [_invoice("INV-0001", "30.00", 1000)]
    assert _reports().collection_rate(books) == pytest.approx(1 / 3, abs=1e-9)


def test_an_overpaid_set_is_above_one() -> None:
    books = [_invoice("INV-0001", "10.00", 1500)]
    assert _reports().collection_rate(books) == pytest.approx(1.5)


def test_the_existing_helpers_are_unchanged() -> None:
    reports = _reports()
    assert reports.total_billed(_books()) == 15000
    assert reports.total_paid(_books()) == 9000


def test_it_is_built_on_the_two_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    reports = _reports()
    monkeypatch.setattr(reports, "total_paid", lambda invoices: 30)
    monkeypatch.setattr(reports, "total_billed", lambda invoices: 120)
    assert reports.collection_rate(_books()) == pytest.approx(0.25)
    monkeypatch.setattr(reports, "total_billed", lambda invoices: 0)
    assert reports.collection_rate(_books()) == 0.0
