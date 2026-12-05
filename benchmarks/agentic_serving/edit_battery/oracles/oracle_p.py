"""Ask p: monthly_totals groups by the due month; the other groupings stay.

Quarterly, yearly and tax totals still group by the issue date, so a change
that is applied to the wrong function or to a shared helper fails here.
"""

from __future__ import annotations

import importlib
from datetime import date
from typing import Any


def _invoice(
    number: str, issued: date, due: date, price: str, region: str = "OR"
) -> Any:
    models = importlib.import_module("billing.models")
    invoice = models.Invoice(
        number=number, customer="Acme", issued=issued, due=due, region=region
    )
    invoice.add_item("work", 1, price)
    return invoice


def _reports() -> Any:
    return importlib.import_module("billing.reports")


def _books() -> list[Any]:
    return [
        _invoice("INV-0001", date(2024, 1, 20), date(2024, 2, 19), "100.00"),
        _invoice("INV-0002", date(2024, 2, 5), date(2024, 2, 20), "50.00"),
        _invoice("INV-0003", date(2024, 2, 25), date(2024, 3, 26), "10.00"),
    ]


def test_monthly_totals_group_by_due_month() -> None:
    assert _reports().monthly_totals(_books()) == {"2024-02": 15000, "2024-03": 1000}


def test_monthly_totals_cross_a_year_end_and_skip_void_invoices() -> None:
    books = [
        _invoice("INV-0001", date(2023, 12, 20), date(2024, 1, 19), "20.00"),
        _invoice("INV-0002", date(2023, 12, 21), date(2023, 12, 31), "5.00"),
        _invoice("INV-0003", date(2023, 12, 1), date(2024, 1, 5), "7.00"),
    ]
    books[2].void()
    totals = _reports().monthly_totals(books)
    assert totals == {"2023-12": 500, "2024-01": 2000}
    assert list(totals) == ["2023-12", "2024-01"]


def test_monthly_totals_of_nothing_is_empty() -> None:
    assert _reports().monthly_totals([]) == {}


def test_quarterly_and_yearly_totals_still_use_the_issue_date() -> None:
    books = [_invoice("INV-0001", date(2023, 12, 20), date(2024, 1, 19), "100.00")]
    books.append(_invoice("INV-0002", date(2024, 3, 20), date(2024, 4, 19), "10.00"))
    reports = _reports()
    assert reports.quarterly_totals(books) == {"2023-Q4": 10000, "2024-Q1": 1000}
    assert reports.yearly_totals(books) == {"2023": 10000, "2024": 1000}


def test_monthly_tax_still_uses_the_issue_date() -> None:
    books = [_invoice("INV-0001", date(2024, 3, 20), date(2024, 4, 19), "100.00", "WA")]
    assert _reports().monthly_tax(books) == {"2024-03": 650}


def test_reports_built_on_monthly_totals_follow_it() -> None:
    reports = _reports()
    assert reports.busiest_month(_books()) == "2024-02"
    text = reports.render_monthly(_books())
    assert "2024-02" in text
    assert "2024-01" not in text
