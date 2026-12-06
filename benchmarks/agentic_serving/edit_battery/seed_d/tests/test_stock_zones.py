# mypy: ignore-errors
from __future__ import annotations

import pytest
from stock_helpers import make_ledger
from stockroom.output.labels import bin_tag, bin_tags
from stockroom.zones import bins_by_zone, crowded_zones, zone_fill, zone_of


def test_bins_are_grouped_by_zone() -> None:
    zones = bins_by_zone(make_ledger())
    assert list(zones) == ["A", "B", "C"]
    assert [b.code for b in zones["A"]] == ["A1", "A2"]


def test_zone_fill_adds_units_and_capacity() -> None:
    assert zone_fill(make_ledger()) == {"A": (182, 350), "B": (15, 100), "C": (10, 20)}


def test_zone_of_and_crowded_zones() -> None:
    ledger = make_ledger()
    assert zone_of(ledger, "B1") == "B"
    with pytest.raises(KeyError):
        zone_of(ledger, "Z9")
    assert crowded_zones(ledger) == []
    assert crowded_zones(ledger, share=0.5) == ["A", "C"]


def test_bin_tags_show_the_fill() -> None:
    ledger = make_ledger()
    assert bin_tag(ledger, "A1") == "A1 (zone A, 105/150)"
    assert bin_tags(ledger)[-1] == "C1 (zone C, 10/20)"
