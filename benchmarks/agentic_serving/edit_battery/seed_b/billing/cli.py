"""Command line interface: ``python -m billing.cli <command>``."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from datetime import date

from . import reports
from .dates import add_days, parse_date
from .export import write_csv
from .models import Invoice, LineItem
from .money import format_money, parse_money
from .pricing import amount_paid, balance_due, invoice_total
from .render import render_invoice, render_table
from .store import InvoiceStore
from .validation import validate_payment

DEFAULT_STORE = "invoices.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="billing")
    parser.add_argument(
        "--store",
        default=os.environ.get("BILLING_STORE", DEFAULT_STORE),
        help="invoice file (default: $BILLING_STORE or invoices.json)",
    )
    parser.add_argument("--today", help="pretend today is this date (YYYY-MM-DD)")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="create an invoice")
    add.add_argument("customer")
    add.add_argument("--item", action="append", required=True, metavar="DESC:QTY:PRICE")
    add.add_argument("--terms", type=int, default=30, help="days until due")
    add.add_argument("--issued", help="issue date (default: today)")
    add.add_argument("--region", default="default")
    add.add_argument("--discount", help="discount code")

    listing = sub.add_parser("list", help="list invoices")
    listing.add_argument("--customer")
    listing.add_argument("--unpaid", action="store_true")

    show = sub.add_parser("show", help="show one invoice")
    show.add_argument("number")

    pay = sub.add_parser("pay", help="record a payment")
    pay.add_argument("number")
    pay.add_argument("amount")
    pay.add_argument("--method", default="bank")

    void = sub.add_parser("void", help="void an invoice")
    void.add_argument("number")

    sub.add_parser("overdue", help="list overdue invoices")

    report = sub.add_parser("report", help="print a report")
    report.add_argument(
        "kind", choices=["summary", "monthly", "quarterly", "aging", "top"]
    )

    export = sub.add_parser("export", help="write all invoices to a CSV file")
    export.add_argument("path")
    return parser


def _today(args: argparse.Namespace) -> date:
    return parse_date(args.today) if args.today else date.today()


def _parse_item(text: str) -> tuple[str, int, str]:
    parts = text.rsplit(":", 2)
    if len(parts) != 3:
        raise ValueError(f"item must look like DESC:QTY:PRICE, got {text!r}")
    return parts[0], int(parts[1]), parts[2]


def _cmd_add(args: argparse.Namespace, store: InvoiceStore) -> int:
    issued = parse_date(args.issued) if args.issued else _today(args)
    invoice = Invoice(
        number=store.next_number(),
        customer=args.customer,
        issued=issued,
        due=add_days(issued, args.terms),
        region=args.region,
        discount_code=args.discount,
    )
    for text in args.item:
        description, quantity, price = _parse_item(text)
        invoice.items.append(LineItem(description, quantity, parse_money(price)))
    store.add(invoice)
    print(f"added {invoice.number} total {format_money(invoice_total(invoice))}")
    return 0


def _cmd_list(args: argparse.Namespace, store: InvoiceStore) -> int:
    invoices = store.all()
    if args.customer:
        invoices = reports.invoices_for_customer(invoices, args.customer)
    if args.unpaid:
        invoices = reports.unpaid_invoices(invoices)
    rows = [
        [i.number, i.customer, i.status, format_money(invoice_total(i))]
        for i in invoices
    ]
    print(render_table(["number", "customer", "status", "total"], rows))
    return 0


def _cmd_show(args: argparse.Namespace, store: InvoiceStore) -> int:
    print(render_invoice(store.get(args.number)))
    return 0


def _cmd_pay(args: argparse.Namespace, store: InvoiceStore) -> int:
    invoice = store.get(args.number)
    cents = validate_payment(parse_money(args.amount))
    invoice.add_payment(cents, _today(args), args.method)
    store.save(invoice)
    print(
        f"paid {format_money(amount_paid(invoice))}, "
        f"owing {format_money(balance_due(invoice))}"
    )
    return 0


def _cmd_void(args: argparse.Namespace, store: InvoiceStore) -> int:
    invoice = store.get(args.number)
    invoice.void()
    store.save(invoice)
    print(f"voided {invoice.number}")
    return 0


def _cmd_overdue(args: argparse.Namespace, store: InvoiceStore) -> int:
    print(reports.render_overdue(store.all(), _today(args)))
    return 0


def _cmd_report(args: argparse.Namespace, store: InvoiceStore) -> int:
    invoices = store.all()
    today = _today(args)
    renderers = {
        "summary": lambda: reports.render_summary(invoices, today),
        "monthly": lambda: reports.render_monthly(invoices),
        "quarterly": lambda: reports.render_quarterly(invoices),
        "aging": lambda: reports.render_aging(invoices, today),
        "top": lambda: reports.render_top_customers(invoices),
    }
    print(renderers[args.kind]())
    return 0


def _cmd_export(args: argparse.Namespace, store: InvoiceStore) -> int:
    count = write_csv(args.path, store.all())
    print(f"wrote {count} invoices to {args.path}")
    return 0


COMMANDS = {
    "add": _cmd_add,
    "list": _cmd_list,
    "show": _cmd_show,
    "pay": _cmd_pay,
    "void": _cmd_void,
    "overdue": _cmd_overdue,
    "report": _cmd_report,
    "export": _cmd_export,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = InvoiceStore(args.store)
    try:
        return COMMANDS[args.command](args, store)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
