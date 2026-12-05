"""Plain-text rendering of invoices and tables."""

from __future__ import annotations

from collections.abc import Sequence

from .dates import format_date
from .models import Invoice, LineItem
from .money import format_money
from .pricing import (
    amount_paid,
    balance_due,
    invoice_discount,
    invoice_subtotal,
    invoice_total,
)
from .tax import invoice_tax


def render_invoice_line(item: LineItem) -> str:
    return (
        f"  {item.description} x{item.quantity} @ {format_money(item.unit_cents)}"
        f" = {format_money(item.total_cents)}"
    )


def render_invoice(invoice: Invoice) -> str:
    lines = [
        f"{invoice.number}  {invoice.customer}",
        f"issued {format_date(invoice.issued)}, due {format_date(invoice.due)}"
        f" ({invoice.status})",
    ]
    lines += [render_invoice_line(item) for item in invoice.items]
    lines.append(f"subtotal {format_money(invoice_subtotal(invoice))}")
    if invoice.discount_code:
        lines.append(
            f"discount {invoice.discount_code} "
            f"-{format_money(invoice_discount(invoice))}"
        )
    lines.append(f"tax {format_money(invoice_tax(invoice))}")
    lines.append(f"total {format_money(invoice_total(invoice))}")
    lines.append(f"paid {format_money(amount_paid(invoice))}")
    lines.append(f"balance {format_money(balance_due(invoice))}")
    return "\n".join(lines)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Left-aligned columns separated by two spaces."""
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row, strict=True)]
    out = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    for row in rows:
        out.append("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))
    return "\n".join(line.rstrip() for line in out)
