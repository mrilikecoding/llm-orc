"""Zones: groups of bins, and how full each group is."""

from __future__ import annotations

from collections import defaultdict

from .capacity import units_in_bin
from .models import Bin, Ledger


def bins_by_zone(ledger: Ledger) -> dict[str, list[Bin]]:
    """Bins grouped by zone, zones and bins in code order."""
    zones: dict[str, list[Bin]] = defaultdict(list)
    for code in sorted(ledger.bins):
        bin_ = ledger.bins[code]
        zones[bin_.zone].append(bin_)
    return dict(sorted(zones.items()))


def zone_fill(ledger: Ledger) -> dict[str, tuple[int, int]]:
    """Units held and units the zone can hold, per zone."""
    fill: dict[str, tuple[int, int]] = {}
    for zone, bins in bins_by_zone(ledger).items():
        used = sum(units_in_bin(ledger.moves, b.code) for b in bins)
        fill[zone] = (used, sum(b.capacity for b in bins))
    return fill


def zone_of(ledger: Ledger, code: str) -> str:
    """The zone a bin is in; raises KeyError for a bin that does not exist."""
    return ledger.bins[code].zone


def crowded_zones(ledger: Ledger, share: float = 0.8) -> list[str]:
    """Zones filled to at least ``share`` of their capacity."""
    return [
        zone
        for zone, (used, room) in zone_fill(ledger).items()
        if room and used / room >= share
    ]
