# mypy: ignore-errors
from __future__ import annotations

import csv
import io
from pathlib import Path

from billing.export import CSV_HEADER, invoices_to_csv, write_csv
from billing.render import render_invoice, render_table
from helpers import make_invoice


def test_csv_has_a_header_and_one_row_per_invoice() -> None:
    rows = list(csv.reader(io.StringIO(invoices_to_csv([make_invoice()]))))
    assert rows[0] == CSV_HEADER
    assert rows[1][0] == "INV-0001"
    assert rows[1][4] == "20.00"
    assert rows[1][6] == "20.00"


def test_csv_quotes_commas_in_names() -> None:
    text = invoices_to_csv([make_invoice(customer="Smith, Jones")])
    assert '"Smith, Jones"' in text


def test_write_csv_returns_the_count(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    assert write_csv(path, [make_invoice(), make_invoice(number="INV-0002")]) == 2
    assert path.read_text(encoding="utf-8").count("\n") == 3


def test_render_invoice_lists_lines_and_totals() -> None:
    invoice = make_invoice(discount_code="FLAT5", items=[("widget", 2, "10.00")])
    text = render_invoice(invoice)
    assert "widget x2 @ $10.00 = $20.00" in text
    assert "discount FLAT5 -$5.00" in text
    assert "total $15.00" in text


def test_render_table_aligns_columns() -> None:
    text = render_table(["a", "bb"], [["xxx", "y"], ["z", "w"]])
    assert text.splitlines() == ["a    bb", "xxx  y", "z    w"]
