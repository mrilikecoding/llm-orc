# mypy: ignore-errors
"""Builders shared by the test files."""

from __future__ import annotations

from datetime import date

from stockroom.models import Bin, Count, Item, Ledger, Movement


def make_item(
    sku: str = "BLT-100",
    name: str = "Hex Bolt M8",
    category: str = "standard",
    unit_cost_cents: int = 25,
    reorder_level: int = 50,
    tags: list[str] | None = None,
) -> Item:
    return Item(sku, name, category, unit_cost_cents, reorder_level, tags or [])


def make_bin(code: str = "A1", zone: str = "A", capacity: int = 150) -> Bin:
    return Bin(code, zone, capacity)


def make_move(
    move_id: int = 1,
    sku: str = "BLT-100",
    kind: str = "receive",
    quantity: int = 10,
    moved: date = date(2024, 3, 4),
    location: str = "A1",
    posted: date | None = None,
) -> Movement:
    return Movement(move_id, sku, kind, quantity, moved, location, posted)


def make_count(
    sku: str = "BLT-100",
    location: str = "A1",
    counted_on: date = date(2024, 6, 3),
    expected: int = 10,
    counted: int = 10,
) -> Count:
    return Count(sku, location, counted_on, expected, counted)


def make_ledger() -> Ledger:
    """Seven items, four bins, eleven movements (two unposted) and two counts."""
    ledger = Ledger()
    for item in (
        make_item(tags=["fastener"]),
        make_item("BLT-200", "Hex Bolt M12", unit_cost_cents=40, reorder_level=30),
        make_item("GLV-010", "Work Gloves", unit_cost_cents=450, reorder_level=20),
        make_item("MLK-001", "Milk 1L", "perishable", 120, 40),
        make_item("PNT-500", "Paint Pot 5L", "bulky", 2200, 6, ["paint"]),
        make_item("TPE-001", "The Packing Tape", unit_cost_cents=180, reorder_level=25),
        make_item("ZIP-900", "Cable Ties", unit_cost_cents=60, reorder_level=0),
    ):
        ledger.items[item.sku] = item
    for bin_ in (
        make_bin("A1", "A", 150),
        make_bin("A2", "A", 200),
        make_bin("B1", "B", 100),
        make_bin("C1", "C", 20),
    ):
        ledger.bins[bin_.code] = bin_
    d = date
    ledger.moves.extend(
        [
            make_move(1, "BLT-100", "receive", 200, d(2024, 3, 4), "A2", d(2024, 3, 5)),
            make_move(2, "BLT-200", "receive", 80, d(2024, 3, 6), "A1", d(2024, 3, 6)),
            make_move(
                3, "GLV-010", "receive", 40, d(2024, 3, 12), "A1", d(2024, 3, 14)
            ),
            make_move(4, "MLK-001", "receive", 60, d(2024, 4, 2), "B1", d(2024, 4, 2)),
            make_move(5, "BLT-100", "ship", 120, d(2024, 4, 9), "A2", d(2024, 4, 10)),
            make_move(6, "GLV-010", "ship", 25, d(2024, 4, 15), "A1", d(2024, 4, 15)),
            make_move(7, "MLK-001", "ship", 45, d(2024, 4, 22), "B1", d(2024, 4, 23)),
            make_move(8, "PNT-500", "receive", 10, d(2024, 5, 6), "C1", d(2024, 5, 8)),
            make_move(9, "BLT-200", "ship", 20, d(2024, 5, 20), "A1"),
            make_move(10, "TPE-001", "receive", 30, d(2024, 5, 27), "A1"),
            make_move(
                11, "BLT-100", "adjust", -3, d(2024, 5, 14), "A2", d(2024, 5, 14)
            ),
        ]
    )
    ledger.counts.extend(
        [
            make_count("GLV-010", "A1", d(2024, 6, 3), 15, 10),
            make_count("PNT-500", "C1", d(2024, 6, 3), 10, 4),
        ]
    )
    return ledger
