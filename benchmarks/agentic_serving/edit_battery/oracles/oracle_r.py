"""Ask r: sales tax rounds half up. Nothing else changes how it rounds.

Discounts and late fees round half to even and keep doing so, tax is still
worked out per line, and values that are not half a cent keep rounding to the
nearest cent.
"""

from __future__ import annotations

import importlib
from datetime import date
from typing import Any


def _invoice(*prices: str, region: str, code: str | None = None) -> Any:
    models = importlib.import_module("billing.models")
    invoice = models.Invoice(
        number="INV-0001",
        customer="Acme",
        issued=date(2024, 1, 1),
        due=date(2024, 1, 31),
        region=region,
        discount_code=code,
    )
    for price in prices:
        invoice.add_item("work", 1, price)
    return invoice


def test_half_a_cent_of_tax_rounds_up() -> None:
    invoice = _invoice("1.00", region="WA")
    assert importlib.import_module("billing.tax").invoice_tax(invoice) == 7
    assert importlib.import_module("billing.pricing").invoice_total(invoice) == 107


def test_half_a_cent_rounds_up_when_the_lower_cent_is_even_too() -> None:
    # 10.00 at 6.25% is 62.5 cents; 1.00 at 6.5% is 6.5 cents
    tax = importlib.import_module("billing.tax")
    assert tax.invoice_tax(_invoice("10.00", region="TX")) == 63
    assert tax.invoice_tax(_invoice("1.00", region="WA")) == 7


def test_tax_that_is_not_half_a_cent_rounds_to_the_nearest_cent() -> None:
    tax = importlib.import_module("billing.tax")
    assert tax.invoice_tax(_invoice("10.10", region="default")) == 83  # 83.325
    assert tax.invoice_tax(_invoice("19.99", region="CA")) == 145  # 144.9275
    assert tax.invoice_tax(_invoice("2.00", region="WA")) == 13  # exactly 13


def test_tax_is_still_worked_out_per_line() -> None:
    tax = importlib.import_module("billing.tax")
    assert tax.invoice_tax(_invoice("1.00", "1.00", region="WA")) == 14


def test_discounts_still_round_half_to_even() -> None:
    pricing = importlib.import_module("billing.pricing")
    assert (
        pricing.invoice_discount(_invoice("0.25", region="OR", code="WELCOME10")) == 2
    )
    assert pricing.invoice_discount(_invoice("0.30", region="OR", code="LOYAL15")) == 4


def test_late_fees_still_round_half_to_even() -> None:
    pricing = importlib.import_module("billing.pricing")
    invoice = _invoice("503.00", region="OR")  # 1.5% is 754.5 cents
    assert pricing.late_fee(invoice, date(2024, 3, 1)) == 754


def test_parsing_amounts_still_rounds_half_to_even() -> None:
    money = importlib.import_module("billing.money")
    assert money.to_cents("0.125") == 12
    assert money.to_cents("0.135") == 14
