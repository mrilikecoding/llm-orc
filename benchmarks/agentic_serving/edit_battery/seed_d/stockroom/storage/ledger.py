"""The ledger as one JSON file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..dates import format_date, parse_date
from ..models import Bin, Count, Item, Ledger, Movement
from ..validation import validate_bin, validate_item
from .files import read_json, write_json


def ledger_to_dict(ledger: Ledger) -> dict[str, Any]:
    return {
        "items": [
            {
                "sku": i.sku,
                "name": i.name,
                "category": i.category,
                "unit_cost_cents": i.unit_cost_cents,
                "reorder_level": i.reorder_level,
                "tags": list(i.tags),
            }
            for i in ledger.items.values()
        ],
        "bins": [
            {"code": b.code, "zone": b.zone, "capacity": b.capacity}
            for b in ledger.bins.values()
        ],
        "moves": [
            {
                "move_id": m.move_id,
                "sku": m.sku,
                "kind": m.kind,
                "quantity": m.quantity,
                "moved": format_date(m.moved),
                "location": m.location,
                "posted": format_date(m.posted) if m.posted else None,
            }
            for m in ledger.moves
        ],
        "counts": [
            {
                "sku": c.sku,
                "location": c.location,
                "counted_on": format_date(c.counted_on),
                "expected": c.expected,
                "counted": c.counted,
            }
            for c in ledger.counts
        ],
    }


def ledger_from_dict(data: dict[str, Any]) -> Ledger:
    ledger = Ledger()
    for row in data.get("items", []):
        ledger.items[row["sku"]] = Item(**row)
    for row in data.get("bins", []):
        ledger.bins[row["code"]] = Bin(**row)
    for row in data.get("moves", []):
        ledger.moves.append(
            Movement(
                move_id=row["move_id"],
                sku=row["sku"],
                kind=row["kind"],
                quantity=row["quantity"],
                moved=parse_date(row["moved"]),
                location=row["location"],
                posted=parse_date(row["posted"]) if row["posted"] else None,
            )
        )
    for row in data.get("counts", []):
        ledger.counts.append(
            Count(
                sku=row["sku"],
                location=row["location"],
                counted_on=parse_date(row["counted_on"]),
                expected=row["expected"],
                counted=row["counted"],
            )
        )
    return ledger


class LedgerStore:
    """Loads and saves a whole ledger; a missing file is an empty ledger."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> Ledger:
        return ledger_from_dict(read_json(self.path, {}))

    def save(self, ledger: Ledger) -> None:
        write_json(self.path, ledger_to_dict(ledger))

    def add_item(self, ledger: Ledger, item: Item) -> None:
        validate_item(item)
        if item.sku in ledger.items:
            raise ValueError(f"duplicate sku: {item.sku}")
        ledger.items[item.sku] = item

    def add_bin(self, ledger: Ledger, bin_: Bin) -> None:
        validate_bin(bin_)
        if bin_.code in ledger.bins:
            raise ValueError(f"duplicate bin code: {bin_.code}")
        ledger.bins[bin_.code] = bin_
