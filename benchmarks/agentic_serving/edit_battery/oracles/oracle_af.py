"""Ask af: monthly_throughput counts posts by month, and nothing else moves.

Movements that are not posted yet are left out. Quarterly and yearly throughput
and the weekday, weekly, daily and units-by-month counts keep using the day the
stock was moved, so a change applied to the wrong function or to a shared helper
fails here. The reports built on monthly_throughput follow it, including through the
command line.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest


def _move(move_id: int, moved: date, posted: date | None, sku: str = "BLT-100") -> Any:
    models = importlib.import_module("stockroom.models")
    return models.Movement(
        move_id=move_id,
        sku=sku,
        kind="receive",
        quantity=5,
        moved=moved,
        location="A1",
        posted=posted,
    )


def _analytics() -> Any:
    return importlib.import_module("stockroom.analytics")


def _moves() -> list[Any]:
    return [
        _move(1, date(2024, 1, 20), date(2024, 2, 5)),
        _move(2, date(2024, 2, 5), date(2024, 2, 20)),
        _move(3, date(2024, 2, 25), date(2024, 3, 12)),
        _move(4, date(2024, 3, 1), None),
    ]


def test_movements_are_counted_in_the_month_they_were_posted() -> None:
    assert _analytics().monthly_throughput(_moves()) == {"2024-02": 2, "2024-03": 1}


def test_a_posting_that_crosses_a_year_end_and_unposted_movements() -> None:
    moves = [
        _move(1, date(2023, 12, 20), date(2024, 1, 5)),
        _move(2, date(2023, 12, 21), date(2023, 12, 30)),
        _move(3, date(2023, 12, 1), None),
    ]
    totals = _analytics().monthly_throughput(moves)
    assert totals == {"2023-12": 1, "2024-01": 1}
    assert list(totals) == ["2023-12", "2024-01"]


def test_nothing_posted_is_empty() -> None:
    analytics = _analytics()
    assert analytics.monthly_throughput([]) == {}
    assert analytics.monthly_throughput([_move(1, date(2024, 1, 2), None)]) == {}


def test_the_other_groupings_still_use_the_day_it_was_moved() -> None:
    moves = [
        _move(1, date(2023, 12, 20), date(2024, 1, 5)),
        _move(2, date(2024, 3, 20), date(2024, 4, 19)),
        _move(3, date(2024, 3, 27), None),
    ]
    analytics = _analytics()
    assert analytics.quarterly_throughput(moves) == {"2023-Q4": 1, "2024-Q1": 2}
    assert analytics.yearly_throughput(moves) == {"2023": 1, "2024": 2}
    assert analytics.daily_throughput(moves) == {
        date(2023, 12, 20): 1,
        date(2024, 3, 20): 1,
        date(2024, 3, 27): 1,
    }
    assert analytics.weekday_throughput(moves) == {"Wed": 3}
    assert analytics.units_by_month(moves, "receive") == {
        "2023-12": 5,
        "2024-03": 10,
    }
    assert analytics.weekly_throughput(moves) == {
        "2023-W51": 1,
        "2024-W12": 1,
        "2024-W13": 1,
    }


def test_reports_built_on_monthly_throughput_follow_it() -> None:
    analytics = _analytics()
    assert analytics.busiest_month(_moves()) == "2024-02"
    assert analytics.month_over_month(_moves()) == {"2024-03": -1}
    assert analytics.render_throughput(_moves()) == "2024-02  2\n2024-03  1"
    assert analytics.throughput_total(_moves()) == 3
    filled = analytics.throughput_filled(_moves(), date(2024, 1, 1), date(2024, 4, 30))
    assert filled == {"2024-01": 0, "2024-02": 2, "2024-03": 1, "2024-04": 0}


def test_the_throughput_report_command_follows_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = importlib.import_module("stockroom.models")
    storage = importlib.import_module("stockroom.storage.ledger")
    cli = importlib.import_module("stockroom.cli")
    ledger = models.Ledger()
    ledger.items["BLT-100"] = models.Item("BLT-100", "Hex Bolt", "standard", 25, 5)
    ledger.bins["A1"] = models.Bin("A1", "A", 500)
    ledger.moves.extend(_moves())
    path = tmp_path / "ledger.json"
    storage.LedgerStore(path).save(ledger)
    assert cli.main(["--store", str(path), "report", "throughput"]) == 0
    assert capsys.readouterr().out.strip() == "2024-02  2\n2024-03  1"
