"""Records: items, bins, movements and counts, and the ledger that holds them."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class Item:
    sku: str
    name: str
    category: str
    unit_cost_cents: int
    reorder_level: int
    tags: list[str] = field(default_factory=list)


@dataclass
class Bin:
    code: str
    zone: str
    capacity: int = 100


@dataclass
class Movement:
    move_id: int
    sku: str
    kind: str
    quantity: int
    moved: date
    location: str
    posted: date | None = None

    @property
    def is_posted(self) -> bool:
        return self.posted is not None

    @property
    def signed_quantity(self) -> int:
        """Units added to the bin (positive) or taken out of it (negative)."""
        return -self.quantity if self.kind == "ship" else self.quantity


@dataclass
class Count:
    sku: str
    location: str
    counted_on: date
    expected: int
    counted: int


@dataclass
class Ledger:
    items: dict[str, Item] = field(default_factory=dict)
    bins: dict[str, Bin] = field(default_factory=dict)
    moves: list[Movement] = field(default_factory=list)
    counts: list[Count] = field(default_factory=list)

    def item(self, sku: str) -> Item:
        return self.items[sku]

    def bin(self, code: str) -> Bin:
        return self.bins[code]

    def next_move_id(self) -> int:
        return max((move.move_id for move in self.moves), default=0) + 1
