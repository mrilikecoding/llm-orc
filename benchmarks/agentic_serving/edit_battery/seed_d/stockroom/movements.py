"""Receiving, shipping and adjusting stock, posting movements, and counting."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from .capacity import can_store, units_in_bin
from .errors import (
    AlreadyPostedError,
    CapacityExceededError,
    InsufficientStockError,
    NotFoundError,
)
from .models import Count, Ledger, Movement
from .validation import validate_quantity


def on_hand(moves: Iterable[Movement], sku: str, location: str | None = None) -> int:
    """Units of an item in one bin, or in every bin when no bin is given."""
    return sum(
        m.signed_quantity
        for m in moves
        if m.sku == sku and (location is None or m.location == location)
    )


def _check_records(ledger: Ledger, sku: str, location: str) -> None:
    if sku not in ledger.items:
        raise NotFoundError(f"no such item: {sku}")
    if location not in ledger.bins:
        raise NotFoundError(f"no such bin: {location}")


def receive(
    ledger: Ledger, sku: str, quantity: int, location: str, day: date
) -> Movement:
    """Put a lot into a bin. Raises when the lot does not fit."""
    _check_records(ledger, sku, location)
    validate_quantity(quantity)
    capacity = ledger.bins[location].capacity
    if not can_store(units_in_bin(ledger.moves, location), quantity, capacity):
        raise CapacityExceededError(f"{location} cannot take {quantity} more units")
    move = Movement(ledger.next_move_id(), sku, "receive", quantity, day, location)
    ledger.moves.append(move)
    return move


def ship(ledger: Ledger, sku: str, quantity: int, location: str, day: date) -> Movement:
    """Take units out of a bin. Raises when the bin holds fewer than that."""
    _check_records(ledger, sku, location)
    validate_quantity(quantity)
    if on_hand(ledger.moves, sku, location) < quantity:
        raise InsufficientStockError(f"{location} holds too few of {sku}")
    move = Movement(ledger.next_move_id(), sku, "ship", quantity, day, location)
    ledger.moves.append(move)
    return move


def adjust(ledger: Ledger, sku: str, delta: int, location: str, day: date) -> Movement:
    """Correct the ledger by a signed number of units (found or lost stock)."""
    _check_records(ledger, sku, location)
    if delta == 0:
        raise ValueError("an adjustment of zero units changes nothing")
    if delta < 0 and on_hand(ledger.moves, sku, location) + delta < 0:
        raise InsufficientStockError(f"{location} holds too few of {sku}")
    move = Movement(ledger.next_move_id(), sku, "adjust", delta, day, location)
    ledger.moves.append(move)
    return move


def post_movement(ledger: Ledger, move_id: int, day: date) -> Movement:
    """Mark a movement as posted to the books on ``day``."""
    for move in ledger.moves:
        if move.move_id == move_id:
            if move.posted is not None:
                raise AlreadyPostedError(f"movement {move_id} is already posted")
            move.posted = day
            return move
    raise NotFoundError(f"no such movement: {move_id}")


def record_count(
    ledger: Ledger, sku: str, location: str, counted: int, day: date
) -> Count:
    """Store the result of counting an item in a bin against the ledger."""
    _check_records(ledger, sku, location)
    if counted < 0:
        raise ValueError("a count cannot be negative")
    expected = on_hand(ledger.moves, sku, location)
    count = Count(sku, location, day, expected, counted)
    ledger.counts.append(count)
    return count


def movements_for(ledger: Ledger, sku: str) -> list[Movement]:
    """Movements of one item, oldest first."""
    return sorted(
        (m for m in ledger.moves if m.sku == sku), key=lambda m: (m.moved, m.move_id)
    )
