"""Short text labels for shelves and bins."""

from __future__ import annotations

from ..capacity import units_in_bin
from ..models import Ledger


def bin_tag(ledger: Ledger, code: str) -> str:
    """A bin as it is written on the shelf: "A1 (zone A, 105/150)"."""
    bin_ = ledger.bins[code]
    used = units_in_bin(ledger.moves, code)
    return f"{bin_.code} (zone {bin_.zone}, {used}/{bin_.capacity})"


def bin_tags(ledger: Ledger) -> list[str]:
    return [bin_tag(ledger, code) for code in sorted(ledger.bins)]
