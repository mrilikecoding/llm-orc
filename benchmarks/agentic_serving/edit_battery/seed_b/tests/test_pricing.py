# mypy: ignore-errors
from __future__ import annotations

from datetime import date

from billing.pricing import (
    amount_paid,
    balance_due,
    invoice_discount,
    invoice_subtotal,
    invoice_total,
    is_paid,
    late_fee,
)
from helpers import make_invoice


def test_total_without_tax_or_discount() -> None:
    invoice = make_invoice(items=[("a", 2, "10.00"), ("b", 1, "5.50")])
    assert invoice_subtotal(invoice) == 2550
    assert invoice_total(invoice) == 2550


def test_tax_is_added_per_taxable_line() -> None:
    invoice = make_invoice(region="TX", items=[("a", 1, "10.40")])
    invoice.add_item("service", 1, "10.00", taxable=False)
    assert invoice_total(invoice) == 1040 + 1000 + 65


def test_discount_comes_off_the_subtotal() -> None:
    invoice = make_invoice(discount_code="WELCOME10", items=[("a", 1, "50.00")])
    assert invoice_discount(invoice) == 500
    assert invoice_total(invoice) == 4500


def test_balance_follows_payments() -> None:
    invoice = make_invoice()
    invoice.add_payment(500, date(2024, 3, 5))
    assert amount_paid(invoice) == 500
    assert balance_due(invoice) == 1500
    assert not is_paid(invoice)
    invoice.add_payment(1500, date(2024, 3, 9), "card")
    assert is_paid(invoice)


def test_void_invoice_owes_nothing() -> None:
    invoice = make_invoice()
    invoice.void()
    assert balance_due(invoice) == 0
    assert not is_paid(invoice)


def test_late_fee_has_a_minimum() -> None:
    invoice = make_invoice(issued=date(2024, 1, 1), terms=10)
    assert late_fee(invoice, date(2024, 2, 1)) == 500


def test_late_fee_is_a_share_of_a_large_balance() -> None:
    invoice = make_invoice(issued=date(2024, 1, 1), terms=10, items=[("a", 1, "1000")])
    assert late_fee(invoice, date(2024, 2, 1)) == 1500


def test_no_late_fee_before_the_due_date_or_once_paid() -> None:
    invoice = make_invoice(issued=date(2024, 1, 1), terms=30)
    assert late_fee(invoice, date(2024, 1, 15)) == 0
    invoice.add_payment(2000, date(2024, 1, 20))
    assert late_fee(invoice, date(2024, 3, 1)) == 0
