# mypy: ignore-errors
"""Builders shared by the test files."""

from __future__ import annotations

from datetime import date, timedelta

from billing.models import Invoice


def make_invoice(
    number: str = "INV-0001",
    customer: str = "Acme",
    issued: date = date(2024, 3, 1),
    terms: int = 30,
    items: list[tuple[str, int, str]] | None = None,
    region: str = "OR",
    discount_code: str | None = None,
) -> Invoice:
    """An invoice with the given lines (description, quantity, price in dollars).

    The default region has no sales tax, so totals are the plain line sums.
    """
    invoice = Invoice(
        number=number,
        customer=customer,
        issued=issued,
        due=issued + timedelta(days=terms),
        region=region,
        discount_code=discount_code,
    )
    for description, quantity, price in items or [("widget", 2, "10.00")]:
        invoice.add_item(description, quantity, price)
    return invoice
