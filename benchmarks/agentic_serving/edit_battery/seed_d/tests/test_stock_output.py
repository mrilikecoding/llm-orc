# mypy: ignore-errors
from __future__ import annotations

import csv
import io
from datetime import date
from pathlib import Path

from stock_helpers import make_bin, make_item, make_ledger
from stockroom import catalog
from stockroom.output.export import CSV_HEADER, items_to_csv, write_items_csv
from stockroom.output.render import (
    render_bin,
    render_daily_report,
    render_item,
    render_move_line,
    render_stock,
    render_writeoff_table,
)
from stockroom.output.table import bullet_list, render_table


def test_render_table_pads_columns() -> None:
    text = render_table(["a", "bb"], [["xxx", "y"], ["z", "wwww"]])
    assert text.splitlines() == ["a    bb", "xxx  y", "z    wwww"]
    assert bullet_list(["one", "two"]) == "- one\n- two"


def test_one_line_renderers() -> None:
    ledger = make_ledger()
    assert render_item(make_item()) == "BLT-100  Hex Bolt M8 (standard)"
    assert render_bin(make_bin("A1", "A", 150)) == "A1  zone A, holds up to 150"
    assert render_move_line(ledger, ledger.moves[0]) == (
        "2024-03-04 receive 200 Hex Bolt M8 (posted)"
    )
    assert render_move_line(ledger, ledger.moves[8]) == (
        "2024-05-20 ship 20 Hex Bolt M12 (unposted)"
    )


def test_stock_table_shows_units_on_hand() -> None:
    ledger = make_ledger()
    items = catalog.items_in_bin(ledger, "B1")
    assert render_stock(ledger, items, None).splitlines() == [
        "sku      name     on hand",
        "MLK-001  Milk 1L  15",
    ]
    assert (
        render_stock(ledger, catalog.items_in_bin(ledger, "A1"), "A1").count("\n") == 3
    )


def test_write_off_table() -> None:
    lines = render_writeoff_table(make_ledger()).splitlines()
    assert lines[0].split() == ["item", "written", "off"]
    assert lines[1].split() == ["Paint", "Pot", "5L", "$66.00"]


def test_the_daily_report_has_its_sections() -> None:
    text = render_daily_report(make_ledger(), date(2024, 6, 1))
    assert text.startswith("Stock report for 2024-06-01")
    assert "  on hand  $402.75" in text
    assert "Reorder (4)" in text
    assert "  Milk 1L: 15 on hand, point 50" in text
    assert "Out of stock (1)" in text
    assert "  Cable Ties at $0.60 a unit" in text
    assert "Waiting to be posted (2 of 2)" in text
    assert "  A: 182 of 350 units" in text
    assert "  Paint Pot 5L  $66.00" in text


def test_csv_export_quotes_what_needs_it() -> None:
    items = [make_item("A-1", 'Bolt, "big"', unit_cost_cents=1234)]
    rows = list(csv.reader(io.StringIO(items_to_csv(items))))
    assert rows[0] == CSV_HEADER
    assert rows[1] == ["A-1", 'Bolt, "big"', "standard", "12.34", "50"]


def test_write_items_csv_returns_the_count(tmp_path: Path) -> None:
    path = tmp_path / "items.csv"
    assert write_items_csv(path, make_ledger().items.values()) == 7
    assert len(path.read_text().splitlines()) == 8
