"""How many units a bin can hold."""

from __future__ import annotations

from collections.abc import Iterable

from .models import Movement


def units_in_bin(moves: Iterable[Movement], location: str) -> int:
    """Units in the bin now: receipts and adjustments in, shipments out."""
    return sum(m.signed_quantity for m in moves if m.location == location)


def can_store(used: int, quantity: int, capacity: int) -> bool:
    """A lot fits while it does not take the bin past its capacity."""
    return used + quantity <= capacity


def room_left(used: int, capacity: int) -> int:
    return max(0, capacity - used)
