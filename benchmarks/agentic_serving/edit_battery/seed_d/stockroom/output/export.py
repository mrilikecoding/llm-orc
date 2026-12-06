"""CSV export of the item list."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from pathlib import Path

from ..models import Item
from ..money import plain_amount

CSV_HEADER = ["sku", "name", "category", "unit_cost", "reorder_level"]


def item_row(item: Item) -> list[str]:
    return [
        item.sku,
        item.name,
        item.category,
        plain_amount(item.unit_cost_cents),
        str(item.reorder_level),
    ]


def items_to_csv(items: Iterable[Item]) -> str:
    """One header row, then one row per item, as CSV text."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    for item in items:
        writer.writerow(item_row(item))
    return buffer.getvalue()


def write_items_csv(path: str | Path, items: Iterable[Item]) -> int:
    """Write the CSV file and return the number of items written."""
    rows = list(items)
    Path(path).write_text(items_to_csv(rows), encoding="utf-8")
    return len(rows)
