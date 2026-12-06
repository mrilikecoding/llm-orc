"""Ask y: stats.on_time_rate(loans), built on returned_count and late_count."""

from __future__ import annotations

import importlib
from datetime import date
from typing import Any

import pytest


def _stats() -> Any:
    return importlib.import_module("lending.stats")


def _loan(loan_id: int, due: date, returned: date | None) -> Any:
    models = importlib.import_module("lending.models")
    return models.Loan(
        loan_id=loan_id,
        book_id=f"B{loan_id:03d}",
        member_id="M001",
        borrowed=date(2024, 3, 1),
        due=due,
        returned=returned,
    )


def _loans() -> list[Any]:
    due = date(2024, 3, 22)
    return [
        _loan(1, due, date(2024, 3, 15)),
        _loan(2, due, due),
        _loan(3, due, date(2024, 3, 23)),
        _loan(4, due, date(2024, 3, 20)),
        _loan(5, due, None),
        _loan(6, date(2024, 3, 1), None),
    ]


def test_rate_is_on_time_over_returned_and_open_loans_are_left_out() -> None:
    rate = _stats().on_time_rate(_loans())
    assert isinstance(rate, float)
    assert rate == pytest.approx(0.75)


def test_returning_on_the_due_date_is_on_time() -> None:
    due = date(2024, 3, 22)
    assert _stats().on_time_rate([_loan(1, due, due)]) == 1.0
    assert _stats().on_time_rate([_loan(1, due, date(2024, 3, 23))]) == 0.0


def test_nothing_returned_gives_zero_not_an_error() -> None:
    stats = _stats()
    assert stats.on_time_rate([]) == 0.0
    assert stats.on_time_rate([_loan(1, date(2024, 3, 22), None)]) == 0.0


def test_the_ratio_is_not_rounded_or_scaled() -> None:
    due = date(2024, 3, 22)
    loans = [
        _loan(1, due, due),
        _loan(2, due, due),
        _loan(3, due, date(2024, 4, 1)),
    ]
    assert _stats().on_time_rate(loans) == pytest.approx(2 / 3, abs=1e-9)


def test_the_existing_helpers_are_unchanged() -> None:
    stats = _stats()
    assert stats.returned_count(_loans()) == 4
    assert stats.late_count(_loans()) == 1
    assert [x.loan_id for x in stats.late_returned_loans(_loans())] == [3]


def test_it_works_on_a_list_that_is_only_read_once() -> None:
    loans = _loans()
    assert _stats().on_time_rate(loans) == pytest.approx(0.75)
    assert len(loans) == 6


def test_it_is_built_on_the_two_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    stats = _stats()
    monkeypatch.setattr(stats, "returned_count", lambda loans: 8)
    monkeypatch.setattr(stats, "late_count", lambda loans: 2)
    assert stats.on_time_rate(_loans()) == pytest.approx(0.75)
    monkeypatch.setattr(stats, "returned_count", lambda loans: 0)
    assert stats.on_time_rate(_loans()) == 0.0
