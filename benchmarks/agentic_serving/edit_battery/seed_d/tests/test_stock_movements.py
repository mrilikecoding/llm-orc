# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from stock_helpers import make_bin, make_item, make_ledger
from stockroom import movements
from stockroom.errors import (
    AlreadyPostedError,
    CapacityExceededError,
    InsufficientStockError,
    InvalidRecordError,
    NotFoundError,
)
from stockroom.models import Ledger

DAY = date(2024, 6, 3)


def _small() -> Ledger:
    ledger = Ledger()
    ledger.items["BLT-100"] = make_item()
    ledger.bins["A1"] = make_bin("A1", "A", 100)
    return ledger


def test_receive_adds_a_movement_and_stock() -> None:
    ledger = _small()
    move = movements.receive(ledger, "BLT-100", 60, "A1", DAY)
    assert (move.move_id, move.kind, move.quantity) == (1, "receive", 60)
    assert not move.is_posted
    assert movements.on_hand(ledger.moves, "BLT-100") == 60


def test_a_bin_takes_a_lot_that_fits_exactly_and_refuses_one_that_does_not() -> None:
    ledger = _small()
    movements.receive(ledger, "BLT-100", 60, "A1", DAY)
    movements.receive(ledger, "BLT-100", 40, "A1", DAY)
    with pytest.raises(CapacityExceededError):
        movements.receive(ledger, "BLT-100", 1, "A1", DAY)
    assert len(ledger.moves) == 2


def test_receive_checks_the_records_and_the_quantity() -> None:
    ledger = _small()
    with pytest.raises(NotFoundError, match="no such item"):
        movements.receive(ledger, "NOPE", 5, "A1", DAY)
    with pytest.raises(NotFoundError, match="no such bin"):
        movements.receive(ledger, "BLT-100", 5, "Z9", DAY)
    with pytest.raises(InvalidRecordError, match="positive"):
        movements.receive(ledger, "BLT-100", 0, "A1", DAY)


def test_ship_needs_the_units_in_that_bin() -> None:
    ledger = _small()
    movements.receive(ledger, "BLT-100", 30, "A1", DAY)
    movements.ship(ledger, "BLT-100", 30, "A1", DAY)
    assert movements.on_hand(ledger.moves, "BLT-100", "A1") == 0
    with pytest.raises(InsufficientStockError):
        movements.ship(ledger, "BLT-100", 1, "A1", DAY)


def test_adjust_is_signed_and_cannot_take_a_bin_below_zero() -> None:
    ledger = _small()
    movements.receive(ledger, "BLT-100", 10, "A1", DAY)
    assert movements.adjust(ledger, "BLT-100", -4, "A1", DAY).quantity == -4
    assert movements.adjust(ledger, "BLT-100", 2, "A1", DAY).quantity == 2
    assert movements.on_hand(ledger.moves, "BLT-100") == 8
    with pytest.raises(InsufficientStockError):
        movements.adjust(ledger, "BLT-100", -9, "A1", DAY)
    with pytest.raises(ValueError, match="zero"):
        movements.adjust(ledger, "BLT-100", 0, "A1", DAY)


def test_posting_a_movement_once() -> None:
    ledger = make_ledger()
    move = movements.post_movement(ledger, 9, DAY)
    assert move.posted == DAY
    with pytest.raises(AlreadyPostedError):
        movements.post_movement(ledger, 9, DAY)
    with pytest.raises(NotFoundError):
        movements.post_movement(ledger, 99, DAY)


def test_a_count_records_what_the_ledger_expected() -> None:
    ledger = make_ledger()
    count = movements.record_count(ledger, "BLT-200", "A1", 55, DAY)
    assert (count.expected, count.counted) == (60, 55)
    assert ledger.counts[-1] is count
    with pytest.raises(ValueError, match="negative"):
        movements.record_count(ledger, "BLT-200", "A1", -1, DAY)


def test_movements_for_an_item_come_oldest_first() -> None:
    ledger = make_ledger()
    assert [m.move_id for m in movements.movements_for(ledger, "BLT-100")] == [1, 5, 11]
