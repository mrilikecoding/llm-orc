# mypy: ignore-errors
from __future__ import annotations

from pathlib import Path

import pytest
from billing.store import InvoiceStore, invoice_from_dict, invoice_to_dict
from billing.validation import validate_invoice, validate_number
from helpers import make_invoice


def test_round_trip_through_a_dict() -> None:
    invoice = make_invoice(discount_code="FLAT5")
    invoice.add_payment(300, invoice.issued, "cash")
    assert invoice_from_dict(invoice_to_dict(invoice)) == invoice


def test_add_and_get(tmp_path: Path) -> None:
    store = InvoiceStore(tmp_path / "inv.json")
    store.add(make_invoice())
    assert store.get("INV-0001").customer == "Acme"
    assert [i.number for i in InvoiceStore(tmp_path / "inv.json").all()] == ["INV-0001"]


def test_get_unknown_number(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        InvoiceStore(tmp_path / "inv.json").get("INV-0009")


def test_duplicate_numbers_are_refused(tmp_path: Path) -> None:
    store = InvoiceStore(tmp_path / "inv.json")
    store.add(make_invoice())
    with pytest.raises(ValueError, match="duplicate"):
        store.add(make_invoice())


def test_save_replaces_the_stored_invoice(tmp_path: Path) -> None:
    store = InvoiceStore(tmp_path / "inv.json")
    invoice = store.add(make_invoice())
    invoice.void()
    store.save(invoice)
    assert store.get("INV-0001").is_void


def test_next_number(tmp_path: Path) -> None:
    store = InvoiceStore(tmp_path / "inv.json")
    assert store.next_number() == "INV-0001"
    store.add(make_invoice(number="INV-0007"))
    assert store.next_number() == "INV-0008"


def test_validation_reports_every_problem() -> None:
    invoice = make_invoice(number="7", customer=" ")
    invoice.items.clear()
    problems = validate_invoice(invoice)
    assert len(problems) == 3
    assert not validate_number("7")


def test_invalid_invoice_is_not_stored(tmp_path: Path) -> None:
    store = InvoiceStore(tmp_path / "inv.json")
    with pytest.raises(ValueError, match="customer is required"):
        store.add(make_invoice(customer=""))
    assert store.all() == []
