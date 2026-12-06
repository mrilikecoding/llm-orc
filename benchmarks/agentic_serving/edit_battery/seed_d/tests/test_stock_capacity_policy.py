# mypy: ignore-errors
from __future__ import annotations

import pytest
from stock_helpers import make_item, make_move
from stockroom import policy
from stockroom.capacity import can_store, room_left, units_in_bin
from stockroom.reorder import needs_reorder, order_quantity, reorder_point


def test_a_lot_that_fits_is_stored() -> None:
    assert can_store(0, 10, 100)
    assert can_store(50, 50, 100)
    assert not can_store(100, 1, 100)


def test_room_left_never_goes_below_zero() -> None:
    assert room_left(30, 100) == 70
    assert room_left(100, 100) == 0
    assert room_left(130, 100) == 0


def test_units_in_a_bin_add_receipts_and_take_away_shipments() -> None:
    moves = [
        make_move(1, kind="receive", quantity=50, location="A1"),
        make_move(2, kind="ship", quantity=20, location="A1"),
        make_move(3, kind="adjust", quantity=-5, location="A1"),
        make_move(4, kind="receive", quantity=99, location="A2"),
    ]
    assert units_in_bin(moves, "A1") == 25
    assert units_in_bin(moves, "B9") == 0


def test_the_policy_file_is_read() -> None:
    assert policy.default_capacity() == 100
    assert policy.stale_after_days() == 90
    assert policy.lead_days_for("perishable") == 2
    assert policy.safety_units_for("bulky") == 2
    assert policy.writeoff_percent_for("bulky") == 50


@pytest.mark.parametrize("category", ["unknown", ""])
def test_an_unknown_category_gets_the_standard_rules(category: str) -> None:
    assert policy.lead_days_for(category) == 7
    assert policy.safety_units_for(category) == 5
    assert policy.writeoff_percent_for(category) == 100


def test_reordering_starts_at_the_level_plus_safety_stock() -> None:
    item = make_item(reorder_level=50)
    assert reorder_point(item) == 55
    assert needs_reorder(item, 56) is False
    assert needs_reorder(item, 55) is True
    assert needs_reorder(item, 0) is True


def test_the_order_quantity_refills_to_twice_the_point() -> None:
    item = make_item(reorder_level=50)
    assert order_quantity(item, 40) == 70
    assert order_quantity(item, 400) == 0
