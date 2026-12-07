"""Ask ag: analytics.same_day_rate(moves), built on posted_count and late_post_count."""

from __future__ import annotations

import importlib
from datetime import date
from typing import Any

import pytest


def _analytics() -> Any:
    return importlib.import_module("stockroom.analytics")


def _move(move_id: int, moved: date, posted: date | None) -> Any:
    models = importlib.import_module("stockroom.models")
    return models.Movement(
        move_id=move_id,
        sku="BLT-100",
        kind="ship",
        quantity=3,
        moved=moved,
        location="A1",
        posted=posted,
    )


def _moves() -> list[Any]:
    day = date(2024, 3, 22)
    return [
        _move(1, day, day),
        _move(2, day, day),
        _move(3, day, date(2024, 3, 23)),
        _move(4, date(2024, 3, 20), date(2024, 3, 20)),
        _move(5, day, None),
        _move(6, date(2024, 3, 1), None),
    ]


def test_rate_is_same_day_over_posted_and_unposted_are_left_out() -> None:
    rate = _analytics().same_day_rate(_moves())
    assert isinstance(rate, float)
    assert rate == pytest.approx(0.75)


def test_posting_on_the_day_is_on_time_and_a_day_later_is_not() -> None:
    day = date(2024, 3, 22)
    assert _analytics().same_day_rate([_move(1, day, day)]) == 1.0
    assert _analytics().same_day_rate([_move(1, day, date(2024, 3, 23))]) == 0.0


def test_nothing_posted_gives_zero_not_an_error() -> None:
    analytics = _analytics()
    assert analytics.same_day_rate([]) == 0.0
    assert analytics.same_day_rate([_move(1, date(2024, 3, 22), None)]) == 0.0


def test_the_ratio_is_not_rounded_or_scaled() -> None:
    day = date(2024, 3, 22)
    moves = [_move(1, day, day), _move(2, day, day), _move(3, day, date(2024, 4, 1))]
    assert _analytics().same_day_rate(moves) == pytest.approx(2 / 3, abs=1e-9)


def test_the_existing_helpers_are_unchanged() -> None:
    analytics = _analytics()
    assert analytics.posted_count(_moves()) == 4
    assert analytics.late_post_count(_moves()) == 1
    assert [x.move_id for x in analytics.late_posted_moves(_moves())] == [3]


def test_it_does_not_change_the_list_it_is_given() -> None:
    moves = _moves()
    assert _analytics().same_day_rate(moves) == pytest.approx(0.75)
    assert len(moves) == 6


def test_it_is_built_on_the_two_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    analytics = _analytics()
    monkeypatch.setattr(analytics, "posted_count", lambda moves: 8)
    monkeypatch.setattr(analytics, "late_post_count", lambda moves: 2)
    assert analytics.same_day_rate(_moves()) == pytest.approx(0.75)
    monkeypatch.setattr(analytics, "posted_count", lambda moves: 0)
    assert analytics.same_day_rate(_moves()) == 0.0
