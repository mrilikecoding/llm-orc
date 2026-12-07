# mypy: ignore-errors
from __future__ import annotations

from stock_helpers import make_item, make_ledger
from stockroom import catalog


def _items() -> list:
    return list(make_ledger().items.values())


def test_normalize_and_sort_name_drop_case_spaces_and_articles() -> None:
    assert catalog.normalize("  Hex   BOLT ") == "hex bolt"
    assert catalog.sort_name("The Packing Tape") == "packing tape"
    assert catalog.sort_name("Anchor") == "anchor"


def test_sku_parts() -> None:
    assert catalog.sku_family("blt-100") == "BLT"
    assert catalog.sku_number("BLT-100") == 100
    assert catalog.sku_number("LOOSE") == 0
    assert catalog.name_initial("The Packing Tape") == "P"
    assert catalog.name_initial("5mm Washer") == "#"


def test_search_finds_name_sku_and_tag_in_name_order() -> None:
    items = _items()
    assert [i.sku for i in catalog.search(items, "bolt")] == ["BLT-200", "BLT-100"]
    assert [i.sku for i in catalog.search(items, "fastener")] == ["BLT-100"]
    assert [i.sku for i in catalog.search(items, "pnt-")] == ["PNT-500"]
    assert catalog.search(items, "   ") == []


def test_filters() -> None:
    items = _items()
    assert [i.sku for i in catalog.by_category(items, "BULKY")] == ["PNT-500"]
    assert len(catalog.by_family(items, "blt")) == 2
    assert [i.sku for i in catalog.cheaper_than(items, 50)] == ["BLT-100", "BLT-200"]
    assert [i.sku for i in catalog.costing_between(items, 100, 200)] == [
        "MLK-001",
        "TPE-001",
    ]
    assert [i.sku for i in catalog.with_tags(items, ["paint"])] == ["PNT-500"]


def test_sorting() -> None:
    items = _items()
    assert [i.sku for i in catalog.sorted_by_name(items)][:3] == [
        "ZIP-900",
        "BLT-200",
        "BLT-100",
    ]
    assert catalog.sorted_by_sku(items)[0].sku == "BLT-100"
    assert catalog.sorted_by_cost(items, dearest_first=True)[0].sku == "PNT-500"
    assert catalog.sorted_by_category(items)[0].category == "bulky"


def test_grouping_and_labels() -> None:
    items = _items()
    assert catalog.category_item_counts(items) == {
        "bulky": 1,
        "perishable": 1,
        "standard": 5,
    }
    assert catalog.family_item_counts(items)["BLT"] == 2
    assert catalog.cost_band(99) == "under $1"
    assert catalog.cost_band(100) == "$1 to $10"
    assert catalog.bin_label(make_item("BLT-100")) == "BLT-STA-100"
    assert catalog.largest_family(items) == "BLT"


def test_duplicates_ignore_case() -> None:
    a = make_item("A-1", "Washer")
    b = make_item("A-2", "washer")
    assert catalog.find_duplicates([a, b, make_item("A-3", "Nut")]) == [[a, b]]


def test_paging() -> None:
    items = _items()
    assert len(catalog.paginate(items, 1, 3)) == 3
    assert len(catalog.paginate(items, 3, 3)) == 1
    assert catalog.paginate(items, 0, 3) == []
    assert catalog.page_count(7, 3) == 3
    assert catalog.page_count(0, 3) == 0


def test_stock_aware_listings() -> None:
    ledger = make_ledger()
    assert [i.sku for i in catalog.stocked_items(ledger)] == [
        "BLT-200",
        "BLT-100",
        "MLK-001",
        "TPE-001",
        "PNT-500",
        "GLV-010",
    ]
    assert [i.sku for i in catalog.items_in_bin(ledger, "A1")] == [
        "BLT-200",
        "TPE-001",
        "GLV-010",
    ]
    assert [i.sku for i in catalog.low_stock_items(ledger)] == [
        "ZIP-900",
        "MLK-001",
        "TPE-001",
        "GLV-010",
    ]
    assert [i.sku for i in catalog.search_stocked(ledger, "cable")] == []
