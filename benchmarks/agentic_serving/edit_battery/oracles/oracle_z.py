"""Ask z: a three day grace period on fines, in the one place fines are worked out.

A loan up to three days late costs nothing; from the fourth day every day counts
from the due date. How late a loan is (days_late), which loans are overdue or
were returned late, and the dates themselves do not change, so a change made in
a caller, in the date helpers or in the lateness count fails here. The reports
and commands that print fines follow the rule.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

DUE = date(2024, 3, 22)


def _models() -> Any:
    return importlib.import_module("lending.models")


def _loan(late: int | None, *, open_on: date | None = None, loan_id: int = 1) -> Any:
    """A loan due on DUE that came back ``late`` days after it, or is still out."""
    returned = None if late is None else date.fromordinal(DUE.toordinal() + late)
    return _models().Loan(
        loan_id=loan_id,
        book_id=f"B{loan_id:03d}",
        member_id="M001",
        borrowed=date(2024, 3, 1),
        due=DUE,
        returned=returned,
    )


def _member(kind: str = "adult") -> Any:
    return _models().Member("M001", "Ana Diaz", kind)


def _book() -> Any:
    return _models().Book("B001", "Dune", "Frank Herbert", "scifi", 1965, 1500)


def _fine(loan: Any, kind: str = "adult", today: date = date(2024, 6, 1)) -> int:
    fines = importlib.import_module("lending.fines")
    return int(fines.loan_fine(loan, _member(kind), today))


def test_up_to_three_days_late_costs_nothing() -> None:
    for late in (0, 1, 2, 3):
        assert _fine(_loan(late)) == 0, late


def test_from_the_fourth_day_every_day_counts_from_the_due_date() -> None:
    assert _fine(_loan(4)) == 100
    assert _fine(_loan(5)) == 125
    assert _fine(_loan(10)) == 250


def test_the_grace_period_is_the_same_for_every_member_kind() -> None:
    for kind, rate in (("adult", 25), ("junior", 10), ("senior", 15)):
        assert _fine(_loan(3), kind) == 0, kind
        assert _fine(_loan(4), kind) == 4 * rate, kind
        assert _fine(_loan(9), kind) == 9 * rate, kind


def test_a_book_still_out_follows_the_same_rule() -> None:
    out = _loan(None)
    assert _fine(out, today=date(2024, 3, 25)) == 0
    assert _fine(out, today=date(2024, 3, 26)) == 100
    assert _fine(out, today=date(2024, 3, 20)) == 0


def test_how_late_a_book_is_does_not_change() -> None:
    fines = importlib.import_module("lending.fines")
    assert fines.days_late(_loan(2), date(2024, 6, 1)) == 2
    assert fines.days_late(_loan(7), date(2024, 6, 1)) == 7
    assert fines.days_late(_loan(None), date(2024, 3, 25)) == 3
    assert fines.describe_fine(_loan(7), _member(), _book(), date(2024, 6, 1)) == (
        "Dune: 7 days late, fine $1.75"
    )


def test_overdue_and_late_counts_do_not_wait_for_the_grace_period() -> None:
    stats = importlib.import_module("lending.stats")
    dates = importlib.import_module("lending.dates")
    loans = [_loan(None, loan_id=1), _loan(2, loan_id=2), _loan(5, loan_id=3)]
    assert [x.loan_id for x in stats.overdue_loans(loans, date(2024, 3, 23))] == [1]
    assert stats.late_count(loans) == 2
    assert stats.average_days_late(loans) == 3.5
    assert dates.is_late(DUE, date(2024, 3, 23))


def _library(late_by_member: dict[str, int | None]) -> Any:
    models = _models()
    library = models.Library()
    for number, (name, late) in enumerate(late_by_member.items(), start=1):
        member_id = f"M{number:03d}"
        library.members[member_id] = models.Member(member_id, name, "adult")
        library.books[f"B{number:03d}"] = models.Book(
            f"B{number:03d}", f"Title {number}", "Au Thor", "misc", 2000, 100000
        )
        loan = _loan(late, loan_id=number)
        loan.member_id = member_id
        library.loans.append(loan)
    return library


def test_fine_reports_follow_the_rule() -> None:
    stats = importlib.import_module("lending.stats")
    render = importlib.import_module("lending.output.render")
    library = _library({"Ana Diaz": 3, "Ben Okafor": 4, "Cara Lind": 6})
    today = date(2024, 6, 1)
    assert stats.fines_by_member(library, today) == {"M002": 100, "M003": 150}
    assert stats.total_fines(library, today) == 250
    assert [m.name for m, _ in stats.members_owing(library, today)] == [
        "Cara Lind",
        "Ben Okafor",
    ]
    table = render.render_fines(library, today)
    assert "Ana Diaz" not in table
    assert "Cara Lind $1.50" in " ".join(table.split())
    overdue = stats.render_overdue(
        _library({"Ana Diaz": None, "Ben Okafor": None}), date(2024, 3, 24)
    )
    assert "Ana Diaz 2 days $0.00" in " ".join(overdue.split())


def _store(tmp_path: Path) -> Path:
    models = _models()
    library = models.Library()
    library.members["M001"] = _member()
    library.books["B001"] = _book()
    loan = models.Loan(1, "B001", "M001", date(2024, 3, 1), DUE)
    library.loans.append(loan)
    path = tmp_path / "lib.json"
    importlib.import_module("lending.storage.library").LibraryStore(path).save(library)
    return path


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        ("2024-03-25", "returned Dune\n"),
        ("2024-03-26", "returned Dune, fine $1.00\n"),
    ],
)
def test_the_return_command_follows_the_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], today: str, expected: str
) -> None:
    cli = importlib.import_module("lending.cli")
    store = _store(tmp_path)
    assert cli.main(["--store", str(store), "--today", today, "return", "B001"]) == 0
    assert capsys.readouterr().out == expected


def test_the_fines_command_follows_the_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("lending.cli")
    store = _store(tmp_path)
    assert cli.main(["--store", str(store), "--today", "2024-03-25", "fines"]) == 0
    assert "Ana Diaz" not in capsys.readouterr().out
    assert cli.main(["--store", str(store), "--today", "2024-03-27", "fines"]) == 0
    assert "Ana Diaz $1.25" in " ".join(capsys.readouterr().out.split())
