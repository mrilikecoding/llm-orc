"""What an invoice costs, what has been paid and what is still owed."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from .dates import is_overdue
from .discounts import discount_amount
from .models import Invoice
from .money import round_cents
from .tax import invoice_tax

LATE_FEE_RATE = Decimal("0.015")
LATE_FEE_MINIMUM = 500


def invoice_subtotal(invoice: Invoice) -> int:
    return sum(item.total_cents for item in invoice.items)


def invoice_discount(invoice: Invoice) -> int:
    return discount_amount(invoice.discount_code, invoice_subtotal(invoice))


def invoice_total(invoice: Invoice) -> int:
    """Subtotal, less the discount, plus tax (tax ignores the discount)."""
    return invoice_subtotal(invoice) - invoice_discount(invoice) + invoice_tax(invoice)


def amount_paid(invoice: Invoice) -> int:
    return sum(p.amount_cents for p in invoice.payments)


def balance_due(invoice: Invoice) -> int:
    """What is still owed on an invoice; zero for void or overpaid ones."""
    if invoice.is_void:
        return 0
    return max(invoice_total(invoice) - amount_paid(invoice), 0)


def is_paid(invoice: Invoice) -> bool:
    return not invoice.is_void and balance_due(invoice) == 0


def late_fee(invoice: Invoice, today: date) -> int:
    """A late fee of 1.5% of the balance (at least $5) once an invoice is overdue."""
    balance = balance_due(invoice)
    if balance == 0 or not is_overdue(invoice.due, today):
        return 0
    return max(round_cents(Decimal(balance) * LATE_FEE_RATE), LATE_FEE_MINIMUM)
