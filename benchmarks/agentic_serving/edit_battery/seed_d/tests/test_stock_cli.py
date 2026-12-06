# mypy: ignore-errors
from __future__ import annotations

import csv
from pathlib import Path

import pytest
from stockroom.cli import main
from stockroom.storage.ledger import LedgerStore


def _run(store: Path, *args: str, today: str = "2024-03-01") -> int:
    return main(["--store", str(store), "--today", today, *args])


def _seed(store: Path) -> None:
    assert _run(store, "add-bin", "A1", "--capacity", "60") == 0
    assert _run(store, "add-bin", "B1", "--zone", "B") == 0
    args = ["--cost", "$4.50", "--reorder-level", "5", "--tag", "work"]
    assert _run(store, "add-item", "GLV-010", "Work Gloves", *args) == 0
    args = ["--category", "bulky", "--cost", "22", "--reorder-level", "2"]
    assert _run(store, "add-item", "PNT-500", "Paint Pot 5L", *args) == 0


def test_add_item_and_bin_are_stored(tmp_path: Path) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    ledger = LedgerStore(store).load()
    assert ledger.items["GLV-010"].unit_cost_cents == 450
    assert ledger.items["GLV-010"].tags == ["work"]
    assert ledger.items["PNT-500"].category == "bulky"
    assert ledger.bins["A1"].capacity == 60
    assert ledger.bins["B1"].capacity == 100


def test_receive_ship_and_the_messages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    capsys.readouterr()
    assert _run(store, "receive", "GLV-010", "40", "A1") == 0
    assert "received 40 Work Gloves into A1" in capsys.readouterr().out
    assert _run(store, "ship", "GLV-010", "10", "A1") == 0
    assert "shipped 10 Work Gloves from A1, worth $45.00" in capsys.readouterr().out
    assert _run(store, "ship", "GLV-010", "99", "A1") == 1
    assert "error:" in capsys.readouterr().out


def test_a_lot_too_big_for_the_bin_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    assert _run(store, "receive", "GLV-010", "60", "A1") == 0
    capsys.readouterr()
    assert _run(store, "receive", "GLV-010", "1", "A1") == 1
    assert "error:" in capsys.readouterr().out
    assert len(LedgerStore(store).load().moves) == 1


def test_stock_lists_items_that_are_in_stock_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    _run(store, "receive", "GLV-010", "30", "A1")
    _run(store, "receive", "PNT-500", "9", "B1")
    _run(store, "ship", "PNT-500", "9", "B1")
    capsys.readouterr()
    assert _run(store, "stock") == 0
    out = capsys.readouterr().out
    assert "Work Gloves" in out
    assert "Paint Pot" not in out
    assert _run(store, "stock", "--location", "B1") == 0
    assert "Work Gloves" not in capsys.readouterr().out


def test_stock_low_lists_items_at_their_reorder_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    _run(store, "receive", "GLV-010", "30", "A1")
    _run(store, "receive", "PNT-500", "4", "B1")
    capsys.readouterr()
    assert _run(store, "stock", "--low") == 0
    out = capsys.readouterr().out
    assert "Paint Pot 5L" in out
    assert "Work Gloves" not in out


def test_post_and_the_unposted_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    _run(store, "receive", "GLV-010", "30", "A1")
    _run(store, "ship", "GLV-010", "5", "A1")
    assert _run(store, "post", "1", today="2024-03-04") == 0
    capsys.readouterr()
    assert _run(store, "moves", "--unposted") == 0
    out = capsys.readouterr().out
    assert "ship 5 Work Gloves (unposted)" in out
    assert "receive" not in out
    assert _run(store, "post", "1") == 1
    assert "already posted" in capsys.readouterr().out


def test_a_count_shows_the_shortfall_and_the_write_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    _run(store, "receive", "GLV-010", "30", "A1")
    capsys.readouterr()
    assert _run(store, "count", "GLV-010", "A1", "24") == 0
    assert "Work Gloves: 6 units short, written off $27.00" in capsys.readouterr().out
    assert _run(store, "writeoffs") == 0
    assert "Work Gloves" in capsys.readouterr().out
    assert _run(store, "count", "GLV-010", "A1", "30") == 0
    assert "no shortfall" in capsys.readouterr().out


def test_reports_print_dollars(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    _run(store, "receive", "GLV-010", "30", "A1")
    _run(store, "count", "GLV-010", "A1", "24")
    capsys.readouterr()
    assert _run(store, "report", "summary") == 0
    out = capsys.readouterr().out
    assert "value     $135.00" in out
    assert "written   $27.00" in out
    assert _run(store, "report", "value") == 0
    assert "total  $135.00" in capsys.readouterr().out
    assert _run(store, "report", "daily") == 0
    assert capsys.readouterr().out.startswith("Stock report for 2024-03-01")


def test_search_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "ledger.json"
    _seed(store)
    _run(store, "receive", "GLV-010", "3", "A1")
    capsys.readouterr()
    assert _run(store, "search", "glove") == 0
    assert "Work Gloves (standard)  [3 on hand]" in capsys.readouterr().out
    assert _run(store, "search", "paint", "--stocked") == 0
    assert capsys.readouterr().out == ""
    target = tmp_path / "items.csv"
    assert _run(store, "export", str(target)) == 0
    rows = list(csv.reader(target.open()))
    assert [r[0] for r in rows] == ["sku", "PNT-500", "GLV-010"]


def test_a_bad_date_is_an_error_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "ledger.json"
    assert _run(store, "add-bin", "A1") == 0
    capsys.readouterr()
    assert _run(store, "receive", "X", "1", "A1", today="soon") == 1
    assert "error: not a date" in capsys.readouterr().out
