# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from stock_helpers import make_ledger
from stockroom import analytics as an

TODAY = date(2024, 6, 1)


def _done() -> list:
    return an.posted_moves(make_ledger().moves)


def test_selections() -> None:
    moves = make_ledger().moves
    assert [m.move_id for m in an.unposted_moves(moves)] == [9, 10]
    assert an.posted_count(moves) == 9
    assert an.unposted_count(moves) == 2
    assert [m.move_id for m in an.moves_for_sku(moves, "BLT-100")] == [1, 5, 11]
    assert [m.move_id for m in an.moves_for_location(moves, "B1")] == [4, 7]
    assert len(an.shipments(moves)) == 4
    assert len(an.receipts(moves)) == 6
    assert [m.move_id for m in an.adjustments(moves)] == [11]


def test_late_posting_counts() -> None:
    moves = make_ledger().moves
    assert [m.move_id for m in an.late_posted_moves(moves)] == [1, 3, 5, 7, 8]
    assert an.late_post_count(moves) == 5
    assert [m.move_id for m in an.waiting_too_long(moves, TODAY)] == [9, 10]
    assert [m.move_id for m in an.waiting_too_long(moves, date(2024, 5, 30))] == [9]
    assert an.oldest_unposted(moves).move_id == 9


def test_monthly_quarterly_and_yearly_throughput() -> None:
    done = _done()
    assert an.monthly_throughput(done) == {"2024-03": 3, "2024-04": 4, "2024-05": 2}
    assert an.quarterly_throughput(done) == {"2024-Q1": 3, "2024-Q2": 6}
    assert an.yearly_throughput(done) == {"2024": 9}


def test_busiest_month_and_growth() -> None:
    done = _done()
    assert an.busiest_month(done) == "2024-04"
    assert an.quietest_month(done) == "2024-05"
    assert an.month_over_month(done) == {"2024-04": 1, "2024-05": -2}
    assert an.busiest_month([]) is None


def test_filled_months_include_empty_ones() -> None:
    filled = an.throughput_filled(_done(), date(2024, 2, 1), date(2024, 6, 30))
    assert filled == {
        "2024-02": 0,
        "2024-03": 3,
        "2024-04": 4,
        "2024-05": 2,
        "2024-06": 0,
    }


def test_render_throughput() -> None:
    assert an.render_throughput(_done()) == "2024-03  3\n2024-04  4\n2024-05  2"
    assert an.render_throughput([]) == "no movements"


def test_most_moved_breaks_ties_by_name() -> None:
    ledger = make_ledger()
    ranked = an.most_moved(ledger, ledger.moves, limit=3)
    assert [(i.name, n) for i, n in ranked] == [
        ("Hex Bolt M8", 3),
        ("Hex Bolt M12", 2),
        ("Milk 1L", 2),
    ]
    assert [i.sku for i in an.never_moved(ledger, ledger.moves)] == ["ZIP-900"]


def test_category_numbers() -> None:
    ledger = make_ledger()
    assert an.category_counts(ledger, ledger.moves) == {
        "bulky": 1,
        "perishable": 2,
        "standard": 8,
    }
    assert an.popular_category(ledger, ledger.moves) == "standard"
    assert an.units_shipped_by_sku(ledger.moves)["BLT-100"] == 120
    assert an.net_change(ledger.moves) == 207


def test_stock_levels() -> None:
    ledger = make_ledger()
    assert an.on_hand_by_sku(ledger)["BLT-100"] == 77
    assert an.total_units(ledger) == 207
    assert an.on_hand_by_location(ledger) == {"A1": 105, "A2": 77, "B1": 15, "C1": 10}
    assert [i.sku for i in an.out_of_stock(ledger)] == ["ZIP-900"]
    assert an.items_in_location(ledger, "B1") == {"MLK-001": 15}


def test_reorder_lists_start_with_the_emptiest() -> None:
    ledger = make_ledger()
    assert [i.sku for i in an.items_to_reorder(ledger)] == [
        "MLK-001",
        "GLV-010",
        "ZIP-900",
        "TPE-001",
    ]
    assert [(i.sku, n) for i, n in an.reorder_plan(ledger)] == [
        ("MLK-001", 85),
        ("GLV-010", 35),
        ("ZIP-900", 10),
        ("TPE-001", 30),
    ]
    assert an.render_reorder(ledger).splitlines()[0] == "Milk 1L  order 85"


def test_bins() -> None:
    ledger = make_ledger()
    assert an.bin_fill(ledger)["A1"] == pytest.approx(0.7)
    assert an.fullest_bin(ledger).code == "A1"
    assert an.empty_bins(ledger) == []
    assert an.space_left(ledger) == {"A1": 45, "A2": 123, "B1": 85, "C1": 10}
    assert an.zone_units(ledger) == {"A": 182, "B": 15, "C": 10}


def test_value() -> None:
    ledger = make_ledger()
    assert an.stock_value(ledger) == 40275
    assert an.value_by_category(ledger) == {
        "bulky": 22000,
        "perishable": 1800,
        "standard": 16475,
    }
    assert an.dearest_stock(ledger, limit=1)[0][0].sku == "PNT-500"
    assert an.render_value(ledger).splitlines()[-1] == "total  $402.75"


def test_write_offs_follow_the_counts() -> None:
    ledger = make_ledger()
    assert an.shortfall_by_sku(ledger) == {"GLV-010": 5, "PNT-500": 6}
    assert an.writeoffs_by_sku(ledger) == {"GLV-010": 2250, "PNT-500": 6600}
    assert an.total_writeoffs(ledger) == 8850
    assert [(i.name, c) for i, c in an.items_written_off(ledger)] == [
        ("Paint Pot 5L", 6600),
        ("Work Gloves", 2250),
    ]
    assert an.writeoffs_by_category(ledger) == {"bulky": 6600, "standard": 2250}
    assert an.count_accuracy(ledger) == 0.0
    assert an.render_writeoffs(ledger) == "Paint Pot 5L  $66.00\nWork Gloves  $22.50"


def test_posting_delays() -> None:
    moves = make_ledger().moves
    assert an.posting_delay(moves[2]) == 2
    assert an.posting_delay(moves[8]) is None
    assert an.average_posting_delay(moves) == pytest.approx(7 / 9)
    assert an.median_posting_delay(moves) == 1.0
    assert an.average_posting_delay([]) == 0.0
    assert [m.move_id for m in an.slowest_posts(moves, limit=2)] == [3, 8]


def test_summary_text_uses_dollars() -> None:
    text = an.render_summary(make_ledger(), TODAY)
    assert "items     7" in text
    assert "waiting   2" in text
    assert "written   $88.50" in text
    assert "value     $402.75" in text


def test_render_waiting_lists_the_age_and_the_value() -> None:
    text = an.render_waiting(make_ledger(), TODAY)
    assert "Hex Bolt M12  ship  12 days  $8.00" in text
    assert "The Packing Tape  receive  5 days  $54.00" in text
    assert an.render_waiting(make_ledger(), date(2024, 5, 21)) == "nothing waiting"
