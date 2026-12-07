"""Checks on records before they are stored."""

from __future__ import annotations

from .errors import InvalidRecordError
from .models import Bin, Item
from .policy import CATEGORIES


def validate_item(item: Item) -> Item:
    problems: list[str] = []
    if not item.sku.strip():
        problems.append("sku is empty")
    if not item.name.strip():
        problems.append("name is empty")
    if item.unit_cost_cents < 0:
        problems.append("unit cost is negative")
    if item.reorder_level < 0:
        problems.append("reorder level is negative")
    if item.category not in CATEGORIES:
        problems.append(f"unknown category {item.category!r}")
    if problems:
        raise InvalidRecordError("; ".join(problems))
    return item


def validate_bin(bin_: Bin) -> Bin:
    problems: list[str] = []
    if not bin_.code.strip():
        problems.append("bin code is empty")
    if bin_.capacity <= 0:
        problems.append("capacity must be positive")
    if problems:
        raise InvalidRecordError("; ".join(problems))
    return bin_


def validate_quantity(quantity: int) -> int:
    if quantity <= 0:
        raise InvalidRecordError("quantity must be positive")
    return quantity
