"""CSV export of invoices."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from pathlib import Path

from .dates import format_date
from .models import Invoice
from .money import plain_amount
from .pricing import amount_paid, balance_due, invoice_total

CSV_HEADER = [
    "number",
    "customer",
    "issued",
    "due",
    "total",
    "paid",
    "balance",
    "status",
]


def invoice_row(invoice: Invoice) -> list[str]:
    return [
        invoice.number,
        invoice.customer,
        format_date(invoice.issued),
        format_date(invoice.due),
        plain_amount(invoice_total(invoice)),
        plain_amount(amount_paid(invoice)),
        plain_amount(balance_due(invoice)),
        invoice.status,
    ]


def invoices_to_csv(invoices: Iterable[Invoice]) -> str:
    """One header row, then one row per invoice, as CSV text."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    for invoice in invoices:
        writer.writerow(invoice_row(invoice))
    return buffer.getvalue()


def write_csv(path: str | Path, invoices: Iterable[Invoice]) -> int:
    """Write the CSV file and return the number of invoices written."""
    items = list(invoices)
    Path(path).write_text(invoices_to_csv(items), encoding="utf-8")
    return len(items)
