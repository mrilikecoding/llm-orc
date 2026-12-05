"""Reports over a list of invoices.

Everything here takes plain lists of Invoice objects and returns plain data
(numbers, dicts, lists of tuples) except the render_* functions at the end,
which return text. Void invoices never count towards totals. Amounts are cents.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import date

from .dates import (
    add_days,
    add_months,
    days_between,
    is_overdue,
    month_key,
    month_keys_between,
    quarter_key,
    year_key,
)
from .models import Invoice
from .money import format_money
from .pricing import (
    amount_paid,
    balance_due,
    invoice_discount,
    invoice_total,
    is_paid,
    late_fee,
)
from .render import render_table
from .tax import invoice_tax

AGING_LABELS = ("current", "1-30", "31-60", "61-90", "90+")

KeyFunc = Callable[[Invoice], str]


# --------------------------------------------------------------- selection


def active_invoices(invoices: Iterable[Invoice]) -> list[Invoice]:
    """The invoices that are not void."""
    return [i for i in invoices if not i.is_void]


def invoices_for_customer(invoices: Iterable[Invoice], customer: str) -> list[Invoice]:
    """Invoices for one customer; names are compared ignoring case."""
    wanted = customer.strip().lower()
    return [i for i in invoices if i.customer.strip().lower() == wanted]


def customer_names(invoices: Iterable[Invoice]) -> list[str]:
    """Every distinct customer name, sorted."""
    return sorted({i.customer.strip() for i in invoices})


def paid_invoices(invoices: Iterable[Invoice]) -> list[Invoice]:
    return [i for i in active_invoices(invoices) if is_paid(i)]


def unpaid_invoices(invoices: Iterable[Invoice]) -> list[Invoice]:
    return [i for i in active_invoices(invoices) if balance_due(i) > 0]


def partially_paid_invoices(invoices: Iterable[Invoice]) -> list[Invoice]:
    """Invoices with some payment on them and a balance left."""
    return [i for i in unpaid_invoices(invoices) if amount_paid(i) > 0]


def invoices_issued_between(
    invoices: Iterable[Invoice], start: date, end: date
) -> list[Invoice]:
    """Invoices issued from start to end, both days included."""
    return [i for i in invoices if start <= i.issued <= end]


def invoices_due_between(
    invoices: Iterable[Invoice], start: date, end: date
) -> list[Invoice]:
    """Invoices due from start to end, both days included."""
    return [i for i in invoices if start <= i.due <= end]


def overdue_invoices(invoices: Iterable[Invoice], today: date) -> list[Invoice]:
    """Unpaid invoices past their due date, the oldest due date first."""
    late = [i for i in unpaid_invoices(invoices) if is_overdue(i.due, today)]
    return sorted(late, key=lambda i: (i.due, i.number))


def due_soon(invoices: Iterable[Invoice], today: date, days: int = 7) -> list[Invoice]:
    """Unpaid invoices that fall due within the next number of days."""
    horizon = add_days(today, days)
    soon = [i for i in unpaid_invoices(invoices) if today <= i.due <= horizon]
    return sorted(soon, key=lambda i: (i.due, i.number))


def largest_invoices(invoices: Iterable[Invoice], limit: int = 5) -> list[Invoice]:
    ranked = sorted(active_invoices(invoices), key=invoice_total, reverse=True)
    return ranked[:limit]


def oldest_unpaid(invoices: Iterable[Invoice]) -> Invoice | None:
    """The unpaid invoice with the earliest issue date, if there is one."""
    unpaid = unpaid_invoices(invoices)
    if not unpaid:
        return None
    return min(unpaid, key=lambda i: (i.issued, i.number))


# ------------------------------------------------------------------ totals


def total_billed(invoices: Iterable[Invoice]) -> int:
    """Sum of the totals of all non-void invoices."""
    return sum(invoice_total(i) for i in active_invoices(invoices))


def total_paid(invoices: Iterable[Invoice]) -> int:
    """Sum of the payments received on non-void invoices."""
    return sum(amount_paid(i) for i in active_invoices(invoices))


def total_outstanding(invoices: Iterable[Invoice]) -> int:
    """Sum of the balances still owed."""
    return sum(balance_due(i) for i in active_invoices(invoices))


def total_tax(invoices: Iterable[Invoice]) -> int:
    return sum(invoice_tax(i) for i in active_invoices(invoices))


def total_discounts(invoices: Iterable[Invoice]) -> int:
    return sum(invoice_discount(i) for i in active_invoices(invoices))


def total_late_fees(invoices: Iterable[Invoice], today: date) -> int:
    """Late fees that would be charged today on all overdue invoices."""
    return sum(late_fee(i, today) for i in active_invoices(invoices))


def average_invoice(invoices: Iterable[Invoice]) -> int:
    """Average invoice total in whole cents; zero when there are none."""
    active = active_invoices(invoices)
    if not active:
        return 0
    return total_billed(active) // len(active)


def invoice_count(invoices: Iterable[Invoice]) -> int:
    return len(active_invoices(invoices))


# ---------------------------------------------------------------- grouping


def _group_totals(invoices: Iterable[Invoice], key_for: KeyFunc) -> dict[str, int]:
    """Total billed per group, with the groups in key order."""
    totals: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        totals[key_for(invoice)] += invoice_total(invoice)
    return dict(sorted(totals.items()))


def monthly_totals(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Total billed per month ("2024-03"), by the month the invoice was issued."""
    return _group_totals(invoices, lambda i: month_key(i.issued))


def quarterly_totals(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Total billed per quarter ("2024-Q1"), by the issue date."""
    return _group_totals(invoices, lambda i: quarter_key(i.issued))


def yearly_totals(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Total billed per calendar year, by the issue date."""
    return _group_totals(invoices, lambda i: year_key(i.issued))


def monthly_tax(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Tax charged per month, by the issue date."""
    totals: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        totals[month_key(invoice.issued)] += invoice_tax(invoice)
    return dict(sorted(totals.items()))


def monthly_payments(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Money received per month, by the day each payment was made."""
    totals: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        for payment in invoice.payments:
            totals[month_key(payment.paid_on)] += payment.amount_cents
    return dict(sorted(totals.items()))


def monthly_totals_filled(
    invoices: Iterable[Invoice], start: date, end: date
) -> dict[str, int]:
    """Like monthly_totals, but every month from start to end is present."""
    known = monthly_totals(invoices)
    return {key: known.get(key, 0) for key in month_keys_between(start, end)}


def customer_totals(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Total billed per customer name."""
    totals: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        totals[invoice.customer.strip()] += invoice_total(invoice)
    return dict(sorted(totals.items()))


def customer_balances(invoices: Iterable[Invoice]) -> dict[str, int]:
    """What each customer still owes; customers who owe nothing are left out."""
    owed: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        owed[invoice.customer.strip()] += balance_due(invoice)
    return {name: cents for name, cents in sorted(owed.items()) if cents > 0}


def top_customers(invoices: Iterable[Invoice], limit: int = 5) -> list[tuple[str, int]]:
    """The customers with the most billed, biggest first."""
    ranked = sorted(customer_totals(invoices).items(), key=lambda kv: -kv[1])
    return ranked[:limit]


def payment_method_totals(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Money received per payment method."""
    totals: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        for payment in invoice.payments:
            totals[payment.method] += payment.amount_cents
    return dict(sorted(totals.items()))


def busiest_month(invoices: Iterable[Invoice]) -> str | None:
    """The month with the highest billed total; the earliest wins a tie."""
    totals = monthly_totals(invoices)
    if not totals:
        return None
    return max(totals, key=lambda key: totals[key])


def discount_usage(invoices: Iterable[Invoice]) -> dict[str, int]:
    """How many invoices used each discount code, and how many cents it took off."""
    used: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        if invoice.discount_code:
            used[invoice.discount_code.upper()] += invoice_discount(invoice)
    return dict(sorted(used.items()))


def customer_invoice_counts(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Number of non-void invoices per customer."""
    counts: dict[str, int] = defaultdict(int)
    for invoice in active_invoices(invoices):
        counts[invoice.customer.strip()] += 1
    return dict(sorted(counts.items()))


def repeat_customers(invoices: Iterable[Invoice]) -> list[str]:
    """Customers with more than one invoice."""
    counts = customer_invoice_counts(invoices)
    return [name for name, count in counts.items() if count > 1]


def cumulative_billed(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Running total of the monthly billed totals."""
    running = 0
    out: dict[str, int] = {}
    for key, cents in monthly_totals(invoices).items():
        running += cents
        out[key] = running
    return out


def month_over_month(invoices: Iterable[Invoice]) -> dict[str, int]:
    """Change in the billed total from each month to the next."""
    totals = monthly_totals(invoices)
    keys = list(totals)
    return {
        cur: totals[cur] - totals[prev]
        for prev, cur in zip(keys, keys[1:], strict=False)
    }


# ------------------------------------------------------------------- aging


def invoice_age_days(invoice: Invoice, today: date) -> int:
    """Days since the invoice was issued."""
    return days_between(invoice.issued, today)


def days_overdue(invoice: Invoice, today: date) -> int:
    """Days past the due date; zero when not overdue."""
    if not is_overdue(invoice.due, today):
        return 0
    return days_between(invoice.due, today)


def aging_label(days: int) -> str:
    """Which aging bucket a number of days overdue falls in."""
    if days <= 0:
        return "current"
    if days <= 30:
        return "1-30"
    if days <= 60:
        return "31-60"
    if days <= 90:
        return "61-90"
    return "90+"


def aging_buckets(invoices: Iterable[Invoice], today: date) -> dict[str, int]:
    """Money still owed, grouped by how long it has been overdue.

    Every label in AGING_LABELS is present. Invoices that are paid or void add
    nothing; invoices not yet due are "current".
    """
    buckets = dict.fromkeys(AGING_LABELS, 0)
    for invoice in unpaid_invoices(invoices):
        label = aging_label(days_overdue(invoice, today))
        buckets[label] += balance_due(invoice)
    return buckets


def average_days_to_pay(invoices: Iterable[Invoice]) -> float | None:
    """Average days from issue to the last payment, over fully paid invoices."""
    spans = [
        days_between(i.issued, max(p.paid_on for p in i.payments))
        for i in paid_invoices(invoices)
        if i.payments
    ]
    if not spans:
        return None
    return sum(spans) / len(spans)


# ---------------------------------------------------------------- forecast


def expected_receipts(
    invoices: Iterable[Invoice], today: date, horizon_days: int = 30
) -> int:
    """Balance on unpaid invoices that are due within the horizon, overdue ones
    included."""
    horizon = add_days(today, horizon_days)
    return sum(balance_due(i) for i in unpaid_invoices(invoices) if i.due <= horizon)


def forecast_by_month(
    invoices: Iterable[Invoice], today: date, months: int = 3
) -> dict[str, int]:
    """Balance falling due in each of the next months; overdue balance counts
    towards the current month."""
    keys = [month_key(add_months(today, n)) for n in range(months)]
    forecast = dict.fromkeys(keys, 0)
    for invoice in unpaid_invoices(invoices):
        key = max(month_key(invoice.due), keys[0])
        if key in forecast:
            forecast[key] += balance_due(invoice)
    return forecast


# --------------------------------------------------------------- statement


def customer_statement(invoices: Iterable[Invoice], customer: str) -> list[str]:
    """One text line per invoice for a customer, oldest first, then the balance."""
    mine = sorted(
        active_invoices(invoices_for_customer(invoices, customer)),
        key=lambda i: (i.issued, i.number),
    )
    lines = [
        f"{i.number} {i.issued.isoformat()} total {format_money(invoice_total(i))}"
        f" paid {format_money(amount_paid(i))}"
        for i in mine
    ]
    lines.append(f"balance {format_money(sum(balance_due(i) for i in mine))}")
    return lines


def statement_balance(invoices: Iterable[Invoice], customer: str) -> int:
    """The balance line of customer_statement as a number."""
    mine = active_invoices(invoices_for_customer(invoices, customer))
    return sum(balance_due(i) for i in mine)


# --------------------------------------------------------------- rendering


def render_monthly(invoices: Iterable[Invoice]) -> str:
    rows = [
        [key, format_money(cents)] for key, cents in monthly_totals(invoices).items()
    ]
    return render_table(["month", "billed"], rows)


def render_quarterly(invoices: Iterable[Invoice]) -> str:
    rows = [
        [key, format_money(cents)] for key, cents in quarterly_totals(invoices).items()
    ]
    return render_table(["quarter", "billed"], rows)


def render_top_customers(invoices: Iterable[Invoice], limit: int = 5) -> str:
    rows = [
        [name, format_money(cents)] for name, cents in top_customers(invoices, limit)
    ]
    return render_table(["customer", "billed"], rows)


def render_aging(invoices: Iterable[Invoice], today: date) -> str:
    buckets = aging_buckets(invoices, today)
    rows = [[label, format_money(buckets[label])] for label in AGING_LABELS]
    return render_table(["overdue", "owed"], rows)


def render_forecast(invoices: Iterable[Invoice], today: date, months: int = 3) -> str:
    forecast = forecast_by_month(invoices, today, months)
    rows = [[key, format_money(cents)] for key, cents in forecast.items()]
    return render_table(["month", "expected"], rows)


def render_methods(invoices: Iterable[Invoice]) -> str:
    rows = [
        [method, format_money(cents)]
        for method, cents in payment_method_totals(invoices).items()
    ]
    return render_table(["method", "received"], rows)


def render_overdue(invoices: Iterable[Invoice], today: date) -> str:
    rows = [
        [
            i.number,
            i.customer,
            i.due.isoformat(),
            str(days_overdue(i, today)),
            format_money(balance_due(i)),
        ]
        for i in overdue_invoices(invoices, today)
    ]
    return render_table(["number", "customer", "due", "days", "balance"], rows)


def render_summary(invoices: Iterable[Invoice], today: date) -> str:
    """A few headline numbers, one per line."""
    items = list(invoices)
    return "\n".join(
        [
            f"invoices     {invoice_count(items)}",
            f"billed       {format_money(total_billed(items))}",
            f"paid         {format_money(total_paid(items))}",
            f"outstanding  {format_money(total_outstanding(items))}",
            f"overdue      {len(overdue_invoices(items, today))}",
        ]
    )
