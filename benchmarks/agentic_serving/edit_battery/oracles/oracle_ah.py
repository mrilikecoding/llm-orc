"""Ask ah: a two unit tolerance on write-offs, in the one place they are worked out.

A count up to two units short is not written off; from the third unit the whole
shortfall is. How short a count is (shortfall), the unit write-off and the
shortfall totals do not change, so a change made in a caller, in a sibling
helper or in the shortfall figure fails here. The reports and commands that
print write-offs follow the rule.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest


def _models() -> Any:
    return importlib.import_module("stockroom.models")


def _item(category: str = "standard", cost: int = 450, sku: str = "GLV-010") -> Any:
    return _models().Item(sku, "Work Gloves", category, cost, 5)


def _writeoff(short: int, category: str = "standard", cost: int = 450) -> int:
    counts = importlib.import_module("stockroom.counts")
    return int(counts.writeoff_cents(_item(category, cost), 20, 20 - short))


def test_up_to_two_units_short_costs_nothing() -> None:
    for short in (0, 1, 2):
        assert _writeoff(short) == 0, short


def test_from_the_third_unit_every_missing_unit_counts() -> None:
    assert _writeoff(3) == 1350
    assert _writeoff(4) == 1800
    assert _writeoff(10) == 4500


def test_the_tolerance_is_the_same_for_every_category() -> None:
    for category, unit in (("standard", 200), ("perishable", 200), ("bulky", 100)):
        assert _writeoff(2, category, 200) == 0, category
        assert _writeoff(3, category, 200) == 3 * unit, category
        assert _writeoff(9, category, 200) == 9 * unit, category


def test_a_surplus_is_never_written_off() -> None:
    counts = importlib.import_module("stockroom.counts")
    assert counts.writeoff_cents(_item(), 10, 12) == 0
    assert counts.writeoff_cents(_item(), 10, 10) == 0


def test_how_short_a_count_is_does_not_change() -> None:
    counts = importlib.import_module("stockroom.counts")
    assert counts.shortfall(10, 8) == 2
    assert counts.shortfall(10, 3) == 7
    assert counts.shortfall(10, 12) == 0
    assert counts.unit_writeoff(_item("bulky", 2200)) == 1100
    analytics = importlib.import_module("stockroom.analytics")
    # one exact count, one two short, one three short: only the exact one is exact
    ledger = _ledger({"GLV-010": 2, "PNT-500": 3})
    ledger.counts.append(_models().Count("TPE-001", "A1", date(2024, 6, 1), 20, 20))
    assert analytics.count_accuracy(ledger) == 1 / 3
    assert counts.describe_count(_item(), 10, 3) == (
        "Work Gloves: 7 units short, written off $31.50"
    )


def _ledger(shorts: dict[str, int]) -> Any:
    """One item per entry, each with one count that found ``shorts`` units short."""
    models = _models()
    ledger = models.Ledger()
    kinds = {
        "GLV-010": ("Work Gloves", "standard", 450),
        "PNT-500": ("Paint Pot 5L", "bulky", 2200),
    }
    kinds["TPE-001"] = ("Packing Tape", "standard", 180)
    ledger.bins["A1"] = models.Bin("A1", "A", 500)
    for sku, short in shorts.items():
        name, category, cost = kinds[sku]
        ledger.items[sku] = models.Item(sku, name, category, cost, 1)
        ledger.counts.append(models.Count(sku, "A1", date(2024, 6, 1), 20, 20 - short))
    return ledger


def test_write_off_reports_follow_the_rule() -> None:
    analytics = importlib.import_module("stockroom.analytics")
    render = importlib.import_module("stockroom.output.render")
    ledger = _ledger({"GLV-010": 2, "PNT-500": 3, "TPE-001": 4})
    assert analytics.writeoffs_by_sku(ledger) == {"PNT-500": 3300, "TPE-001": 720}
    assert analytics.total_writeoffs(ledger) == 4020
    assert [i.sku for i, _ in analytics.items_written_off(ledger)] == [
        "PNT-500",
        "TPE-001",
    ]
    assert analytics.writeoffs_by_category(ledger) == {"bulky": 3300, "standard": 720}
    assert analytics.shortfall_by_sku(ledger) == {
        "GLV-010": 2,
        "PNT-500": 3,
        "TPE-001": 4,
    }
    text = " ".join(analytics.render_writeoffs(ledger).split())
    assert "Work Gloves" not in text
    assert "Paint Pot 5L $33.00" in text
    table = " ".join(render.render_writeoff_table(ledger).split())
    assert "Work Gloves" not in table
    assert "Packing Tape $7.20" in table
    assert "written   $40.20" in analytics.render_summary(ledger, date(2024, 6, 2))
    daily = render.render_daily_report(ledger, date(2024, 6, 2))
    assert "Work Gloves  $" not in daily
    assert "  Paint Pot 5L  $33.00" in daily


def _store(tmp_path: Path) -> Path:
    models = _models()
    ledger = models.Ledger()
    ledger.items["GLV-010"] = _item()
    ledger.bins["A1"] = models.Bin("A1", "A", 500)
    ledger.moves.append(
        models.Movement(1, "GLV-010", "receive", 30, date(2024, 3, 1), "A1")
    )
    path = tmp_path / "ledger.json"
    importlib.import_module("stockroom.storage.ledger").LedgerStore(path).save(ledger)
    return path


def test_the_count_and_writeoffs_commands_follow_the_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("stockroom.cli")
    store = ["--store", str(_store(tmp_path)), "--today", "2024-06-01"]
    assert cli.main([*store, "count", "GLV-010", "A1", "28"]) == 0
    capsys.readouterr()
    assert cli.main([*store, "writeoffs"]) == 0
    assert "Work Gloves" not in capsys.readouterr().out
    assert cli.main([*store, "count", "GLV-010", "A1", "26"]) == 0
    assert "4 units short, written off $18.00" in capsys.readouterr().out
    assert cli.main([*store, "writeoffs"]) == 0
    assert "Work Gloves $18.00" in " ".join(capsys.readouterr().out.split())
