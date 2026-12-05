# mypy: ignore-errors
from __future__ import annotations

from datetime import date

from billing import reports
from helpers import make_invoice

TODAY = date(2024, 6, 15)


def _books() -> list:
    a = make_invoice("INV-0001", "Acme", date(2024, 3, 1), 14, [("a", 1, "100.00")])
    b = make_invoice(
        "INV-0002", "Birch & Co", date(2024, 3, 10), 10, [("b", 2, "50.00")]
    )
    c = make_invoice("INV-0003", "acme", date(2024, 4, 2), 20, [("c", 1, "30.00")])
    d = make_invoice("INV-0004", "Dune", date(2024, 4, 20), 10, [("d", 1, "999.00")])
    a.add_payment(10000, date(2024, 3, 12))
    b.add_payment(4000, date(2024, 3, 20), "card")
    d.void()
    return [a, b, c, d]


def test_void_invoices_are_left_out_of_totals() -> None:
    books = _books()
    assert reports.total_billed(books) == 10000 + 10000 + 3000
    assert reports.total_paid(books) == 14000
    assert reports.total_outstanding(books) == 6000 + 3000
    assert reports.invoice_count(books) == 3


def test_selection_helpers() -> None:
    books = _books()
    assert [i.number for i in reports.paid_invoices(books)] == ["INV-0001"]
    assert [i.number for i in reports.unpaid_invoices(books)] == [
        "INV-0002",
        "INV-0003",
    ]
    assert [i.number for i in reports.partially_paid_invoices(books)] == ["INV-0002"]
    assert len(reports.invoices_for_customer(books, "ACME")) == 2
    assert reports.customer_names(books) == ["Acme", "Birch & Co", "Dune", "acme"]


def test_overdue_invoices_oldest_first() -> None:
    books = _books()
    late = reports.overdue_invoices(books, TODAY)
    assert [i.number for i in late] == ["INV-0002", "INV-0003"]
    assert reports.overdue_invoices(books, date(2024, 3, 15)) == []


def test_due_soon() -> None:
    books = _books()
    soon = reports.due_soon(books, date(2024, 4, 18), days=7)
    assert [i.number for i in soon] == ["INV-0003"]


def test_monthly_and_quarterly_totals() -> None:
    books = _books()
    assert reports.monthly_totals(books) == {"2024-03": 20000, "2024-04": 3000}
    assert reports.quarterly_totals(books) == {"2024-Q1": 20000, "2024-Q2": 3000}
    assert reports.yearly_totals(books) == {"2024": 23000}


def test_monthly_payments_by_payment_date() -> None:
    assert reports.monthly_payments(_books()) == {"2024-03": 14000}


def test_filled_months_include_empty_ones() -> None:
    filled = reports.monthly_totals_filled(
        _books(), date(2024, 2, 1), date(2024, 4, 30)
    )
    assert filled == {"2024-02": 0, "2024-03": 20000, "2024-04": 3000}


def test_top_customers_biggest_first() -> None:
    top = reports.top_customers(_books(), limit=2)
    assert top == [("Acme", 10000), ("Birch & Co", 10000)]
    assert reports.top_customers([], 3) == []


def test_customer_balances_leave_out_settled_customers() -> None:
    assert reports.customer_balances(_books()) == {"Birch & Co": 6000, "acme": 3000}


def test_payment_methods() -> None:
    assert reports.payment_method_totals(_books()) == {"bank": 10000, "card": 4000}


def test_average_days_to_pay_uses_fully_paid_invoices_only() -> None:
    assert reports.average_days_to_pay(_books()) == 11
    assert reports.average_days_to_pay([]) is None


def test_expected_receipts_and_forecast() -> None:
    books = _books()
    assert reports.expected_receipts(books, date(2024, 4, 1), 30) == 9000
    forecast = reports.forecast_by_month(books, date(2024, 4, 1), months=2)
    assert forecast == {"2024-04": 9000, "2024-05": 0}


def test_customer_statement() -> None:
    lines = reports.customer_statement(_books(), "Acme")
    assert lines[-1] == "balance $30.00"
    assert len(lines) == 3
    assert reports.statement_balance(_books(), "acme") == 3000


def test_busiest_month_and_growth() -> None:
    books = _books()
    assert reports.busiest_month(books) == "2024-03"
    assert reports.month_over_month(books) == {"2024-04": -17000}
    assert reports.busiest_month([]) is None


def test_render_summary() -> None:
    text = reports.render_summary(_books(), TODAY)
    assert "billed       $230.00" in text
    assert "overdue      2" in text
