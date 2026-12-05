"""Checks applied before an invoice or payment is accepted."""

from __future__ import annotations

import re

from .models import Invoice

_NUMBER = re.compile(r"^INV-\d{4,}$")
STATUSES = ("open", "void")


def validate_number(number: str) -> bool:
    return bool(_NUMBER.match(number))


def require_positive(value: int, name: str) -> int:
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def validate_invoice(invoice: Invoice) -> list[str]:
    """Return every problem found; an empty list means the invoice is fine."""
    problems: list[str] = []
    if not validate_number(invoice.number):
        problems.append(f"bad invoice number: {invoice.number!r}")
    if not invoice.customer.strip():
        problems.append("customer is required")
    if invoice.due < invoice.issued:
        problems.append("due date is before the issue date")
    if invoice.status not in STATUSES:
        problems.append(f"unknown status: {invoice.status!r}")
    if not invoice.items:
        problems.append("an invoice needs at least one line item")
    for item in invoice.items:
        if item.quantity <= 0:
            problems.append(f"quantity must be positive: {item.description!r}")
        if item.unit_cents < 0:
            problems.append(f"price cannot be negative: {item.description!r}")
    return problems


def validate_payment(amount_cents: int) -> int:
    """A payment must be a positive amount of cents."""
    return require_positive(amount_cents, "payment")
