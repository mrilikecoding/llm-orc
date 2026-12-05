"""JSON file storage for invoices."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from .dates import format_date, parse_date
from .models import Invoice, LineItem, Payment
from .validation import validate_invoice


def invoice_to_dict(invoice: Invoice) -> dict[str, Any]:
    return {
        "number": invoice.number,
        "customer": invoice.customer,
        "issued": format_date(invoice.issued),
        "due": format_date(invoice.due),
        "region": invoice.region,
        "discount_code": invoice.discount_code,
        "status": invoice.status,
        "items": [
            {
                "description": i.description,
                "quantity": i.quantity,
                "unit_cents": i.unit_cents,
                "taxable": i.taxable,
            }
            for i in invoice.items
        ],
        "payments": [
            {
                "amount_cents": p.amount_cents,
                "paid_on": format_date(p.paid_on),
                "method": p.method,
            }
            for p in invoice.payments
        ],
    }


def invoice_from_dict(data: dict[str, Any]) -> Invoice:
    issued: date = parse_date(data["issued"])
    return Invoice(
        number=data["number"],
        customer=data["customer"],
        issued=issued,
        due=parse_date(data["due"]),
        items=[LineItem(**item) for item in data["items"]],
        payments=[
            Payment(p["amount_cents"], parse_date(p["paid_on"]), p["method"])
            for p in data["payments"]
        ],
        region=data["region"],
        discount_code=data["discount_code"],
        status=data["status"],
    )


class InvoiceStore:
    """All invoices in one JSON file, created empty on first use."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _write(self, invoices: list[Invoice]) -> None:
        rows = [invoice_to_dict(i) for i in invoices]
        self.path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def all(self) -> list[Invoice]:
        rows = json.loads(self.path.read_text(encoding="utf-8"))
        return [invoice_from_dict(row) for row in rows]

    def get(self, number: str) -> Invoice:
        for invoice in self.all():
            if invoice.number == number:
                return invoice
        raise KeyError(number)

    def add(self, invoice: Invoice) -> Invoice:
        problems = validate_invoice(invoice)
        if problems:
            raise ValueError("; ".join(problems))
        invoices = self.all()
        if any(i.number == invoice.number for i in invoices):
            raise ValueError(f"duplicate invoice number: {invoice.number}")
        invoices.append(invoice)
        self._write(invoices)
        return invoice

    def save(self, invoice: Invoice) -> None:
        """Replace the stored invoice that has the same number."""
        invoices = self.all()
        for index, existing in enumerate(invoices):
            if existing.number == invoice.number:
                invoices[index] = invoice
                self._write(invoices)
                return
        raise KeyError(invoice.number)

    def next_number(self) -> str:
        highest = max((int(i.number[4:]) for i in self.all()), default=0)
        return f"INV-{highest + 1:04d}"
