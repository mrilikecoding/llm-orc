"""Ask x: monthly_circulation counts returns by month, and nothing else moves.

Loans that are still out are left out. Quarterly and yearly circulation, the
weekday, weekly and daily counts keep using the borrowed date, so a change applied to
the wrong function or to a shared helper fails here. The reports built on
monthly_circulation follow it, including through the command line.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest


def _loan(
    loan_id: int, borrowed: date, returned: date | None, member: str = "M001"
) -> Any:
    models = importlib.import_module("lending.models")
    due = date.fromordinal(borrowed.toordinal() + 21)
    return models.Loan(
        loan_id=loan_id,
        book_id=f"B{loan_id:03d}",
        member_id=member,
        borrowed=borrowed,
        due=due,
        returned=returned,
    )


def _stats() -> Any:
    return importlib.import_module("lending.stats")


def _loans() -> list[Any]:
    return [
        _loan(1, date(2024, 1, 20), date(2024, 2, 5)),
        _loan(2, date(2024, 2, 5), date(2024, 2, 20)),
        _loan(3, date(2024, 2, 25), date(2024, 3, 12)),
        _loan(4, date(2024, 3, 1), None),
    ]


def test_loans_are_counted_in_the_month_they_came_back() -> None:
    assert _stats().monthly_circulation(_loans()) == {"2024-02": 2, "2024-03": 1}


def test_a_loan_that_crosses_a_year_end_and_open_loans() -> None:
    loans = [
        _loan(1, date(2023, 12, 20), date(2024, 1, 5)),
        _loan(2, date(2023, 12, 21), date(2023, 12, 30)),
        _loan(3, date(2023, 12, 1), None),
    ]
    totals = _stats().monthly_circulation(loans)
    assert totals == {"2023-12": 1, "2024-01": 1}
    assert list(totals) == ["2023-12", "2024-01"]


def test_nothing_returned_is_empty() -> None:
    stats = _stats()
    assert stats.monthly_circulation([]) == {}
    assert stats.monthly_circulation([_loan(1, date(2024, 1, 2), None)]) == {}


def test_the_other_groupings_still_use_the_borrowed_date() -> None:
    loans = [
        _loan(1, date(2023, 12, 20), date(2024, 1, 5)),
        _loan(2, date(2024, 3, 20), date(2024, 4, 19)),
        _loan(3, date(2024, 3, 27), None),
    ]
    stats = _stats()
    assert stats.quarterly_circulation(loans) == {"2023-Q4": 1, "2024-Q1": 2}
    assert stats.yearly_circulation(loans) == {"2023": 1, "2024": 2}
    assert stats.daily_circulation(loans) == {
        date(2023, 12, 20): 1,
        date(2024, 3, 20): 1,
        date(2024, 3, 27): 1,
    }
    assert stats.weekday_circulation(loans) == {"Wed": 3}
    assert stats.weekly_circulation(loans) == {
        "2023-W51": 1,
        "2024-W12": 1,
        "2024-W13": 1,
    }


def test_reports_built_on_monthly_circulation_follow_it() -> None:
    stats = _stats()
    assert stats.busiest_month(_loans()) == "2024-02"
    assert stats.month_over_month(_loans()) == {"2024-03": -1}
    assert stats.render_circulation(_loans()) == "2024-02  2\n2024-03  1"
    assert stats.circulation_total(_loans()) == 3
    filled = stats.circulation_filled(_loans(), date(2024, 1, 1), date(2024, 4, 30))
    assert filled == {"2024-01": 0, "2024-02": 2, "2024-03": 1, "2024-04": 0}


def test_the_circulation_report_command_follows_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = importlib.import_module("lending.models")
    storage = importlib.import_module("lending.storage.library")
    cli = importlib.import_module("lending.cli")
    library = models.Library()
    library.members["M001"] = models.Member("M001", "Ana Diaz")
    for number in (1, 2, 3, 4):
        library.books[f"B{number:03d}"] = models.Book(
            f"B{number:03d}", f"Title {number}", "Au Thor", "misc", 2000, 100
        )
    library.loans.extend(_loans())
    path = tmp_path / "lib.json"
    storage.LibraryStore(path).save(library)
    assert cli.main(["--store", str(path), "report", "circulation"]) == 0
    assert capsys.readouterr().out.strip() == "2024-02  2\n2024-03  1"
