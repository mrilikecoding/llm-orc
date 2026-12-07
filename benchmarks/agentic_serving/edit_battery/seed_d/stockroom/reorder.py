"""When to buy more of an item."""

from __future__ import annotations

from .models import Item
from .policy import safety_units_for


def reorder_point(item: Item) -> int:
    """The stock level at or below which the item is reordered."""
    return item.reorder_level + safety_units_for(item.category)


def needs_reorder(item: Item, on_hand: int) -> bool:
    """True once the units on hand are at or below the reorder point."""
    return on_hand <= reorder_point(item)


def order_quantity(item: Item, on_hand: int) -> int:
    """Units to order to get back to twice the reorder point."""
    target = reorder_point(item) * 2
    return max(0, target - on_hand)
