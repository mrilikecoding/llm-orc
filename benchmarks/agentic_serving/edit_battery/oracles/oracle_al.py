"""Ask al: ``stock --csv``, through the core writer, the CLI and the README.

Checked through the command line only, so the option may be threaded through
the export module or written in the command. An item name with a comma and a
quotation mark catches a writer that joins fields by hand. The filters of the
command still apply, and the table stays the default. The existing ``export``
command keeps its header and rows.
"""

from __future__ import annotations

import csv
import importlib
import io
import os
from datetime import date
from pathlib import Path

import pytest

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
# name order (the table's order) differs from SKU order: A-2 sorts first
_NAMES = ["Plain Item", 'Bolt, "Big" M8', "Semi; Colon | Bar"]
# every README line except the one about the stock command, which may change but
# must keep its existing options (checked apart)
_README_LINES = (
    "# stockroom",
    "A small warehouse stock ledger. Items, bins, movements and stock counts are",
    "stored in one JSON file; money is whole cents inside the code and dollars on",
    "screen.",
    "## Stock rules",
    "- The rules live in `stockroom/policy.json`: supplier lead time, safety stock",
    "  and the share of cost that is written off, by item category (`standard`,",
    "  `perishable`, `bulky`), plus the default bin capacity.",
    "- A bin holds up to its capacity (100 units unless the bin says otherwise). A",
    "  lot that does not fit in the space left is refused.",
    "- Stock is reordered once the units on hand are at or below the item's reorder",
    "  level plus the safety stock of its category.",
    "- A movement (`receive`, `ship` or `adjust`) counts as stock the day it is made,",
    "  and is posted to the books on a later day. Movements that are not posted yet",
    "  are listed as waiting.",
    "- A stock count that finds fewer units than the ledger expects writes the",
    "  missing units off, at the item's unit cost times the category's write-off",
    "  share.",
    "## Command line",
    "```sh",
    "python -m stockroom.cli --store ledger.json <command>",
    "```",
    "The store defaults to `$STOCKROOM_STORE`, then `ledger.json`. `--today DATE`",
    "makes every command behave as if it were that date.",
    "| Command | What it does |",
    "|---------|--------------|",
    "| `add-item SKU NAME` | add an item (`--category`, "
    "`--cost`, `--reorder-level`, `--tag`) |",
    "| `add-bin CODE` | add a bin (`--zone`, `--capacity`) |",
    "| `receive SKU QTY BIN` | put a lot into a bin |",
    "| `ship SKU QTY BIN` | take units out of a bin |",
    "| `adjust SKU DELTA BIN` | correct a bin by a signed number of units |",
    "| `post ID` | post a movement to the books |",
    "| `count SKU BIN COUNTED` | record a stock count and show any shortfall |",
    "| `moves` | list movements, newest first (`--sku`, `--unposted`) |",
    "| `writeoffs` | list what was written off |",
    "| `search TEXT` | find items by name, SKU or tag (`--stocked`) |",
    "| `report KIND` | `summary`, `throughput`, `movers`, "
    "`categories`, `value`, `reorder`, `writeoffs`, `daily` |",
    "| `export PATH` | write the items to a CSV file |",
    "## Layout",
    "- `stockroom/models.py`: `Item`, `Bin`, `Movement`, `Count`, `Ledger`",
    "- `stockroom/policy.py`, `counts.py`, `capacity.py`, "
    "`reorder.py`: the rules and what they cost",
    "- `stockroom/movements.py`: receiving, shipping, adjusting, posting, counting",
    "- `stockroom/catalog.py`: searching and arranging items",
    "- `stockroom/zones.py`: bins grouped by zone",
    "- `stockroom/analytics.py`: every statistic and report",
    "- `stockroom/storage/`: the JSON file",
    "- `stockroom/output/`: text tables and CSV",
    "- `stockroom/cli.py`: the command line",
    "## Tests",
    "```sh",
    "python -m pytest",
    "```",
)


def _store(tmp_path: Path) -> Path:
    models = importlib.import_module("stockroom.models")
    ledger = models.Ledger()
    ledger.bins["A1"] = models.Bin("A1", "A", 500)
    ledger.bins["B1"] = models.Bin("B1", "B", 500)
    levels = {"A-1": 20, "A-2": 0, "A-3": 3}
    for number, name in enumerate(_NAMES, 1):
        sku = f"A-{number}"
        ledger.items[sku] = models.Item(sku, name, "standard", 100, levels[sku])
    day = date(2024, 3, 1)
    moves = [
        ("A-1", "receive", 10, "A1"),
        ("A-1", "receive", 7, "B1"),
        ("A-2", "receive", 20, "A1"),
        ("A-3", "receive", 5, "B1"),
        ("A-4", "receive", 5, "A1"),
        ("A-4", "ship", 5, "A1"),
    ]
    ledger.items["A-4"] = models.Item("A-4", "Gone", "standard", 100, 0)
    for number, (sku, kind, quantity, where) in enumerate(moves, 1):
        ledger.moves.append(
            models.Movement(number, sku, kind, quantity, day, where, day)
        )
    path = tmp_path / "ledger.json"
    importlib.import_module("stockroom.storage.ledger").LedgerStore(path).save(ledger)
    return path


def _run(tmp_path: Path, capsys: pytest.CaptureFixture[str], *args: str) -> str:
    cli = importlib.import_module("stockroom.cli")
    argv = ["--store", str(_store(tmp_path)), "--today", "2024-03-15", "stock", *args]
    capsys.readouterr()
    assert cli.main(argv) == 0
    return str(capsys.readouterr().out)


def _rows(text: str) -> list[list[str]]:
    return [r for r in csv.reader(io.StringIO(text)) if r]


def test_csv_has_a_header_and_one_quoted_row_per_stocked_item(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(_run(tmp_path, capsys, "--csv"))
    assert rows[0] == ["sku", "name", "on_hand"]
    assert rows[1:] == [
        ["A-2", 'Bolt, "Big" M8', "20"],
        ["A-1", "Plain Item", "17"],
        ["A-3", "Semi; Colon | Bar", "5"],
    ]
    assert all(len(r) == 3 for r in rows)


def test_the_filters_still_apply_to_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    here = _rows(_run(tmp_path, capsys, "--csv", "--location", "A1"))
    assert [(r[0], r[2]) for r in here[1:]] == [("A-2", "20"), ("A-1", "10")]
    low = _rows(_run(tmp_path, capsys, "--csv", "--low"))
    assert [r[0] for r in low[1:]] == ["A-1", "A-3"]
    both = _rows(_run(tmp_path, capsys, "--csv", "--location", "B1", "--low"))
    assert [(r[0], r[2]) for r in both[1:]] == [("A-1", "7"), ("A-3", "5")]


def test_no_items_gives_just_the_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(_run(tmp_path, capsys, "--csv", "--location", "Z9"))
    assert rows == [["sku", "name", "on_hand"]]


def test_the_export_command_keeps_its_header_and_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("stockroom.cli")
    out = tmp_path / "items.csv"
    argv = ["--store", str(_store(tmp_path)), "export", str(out)]
    assert cli.main(argv) == 0
    rows = _rows(out.read_text(encoding="utf-8"))
    assert rows[0] == ["sku", "name", "category", "unit_cost", "reorder_level"]
    assert rows[1] == ["A-2", 'Bolt, "Big" M8', "standard", "1.00", "0"]
    assert len(rows) == 5


def test_the_table_is_still_the_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run(tmp_path, capsys)
    lines = out.splitlines()
    assert lines[0].split() == ["sku", "name", "on", "hand"]
    assert "Plain Item" in out
    assert "Gone" not in out
    assert "sku,name,on_hand" not in out
    assert len(lines) == 4


def test_the_readme_documents_the_option_and_keeps_its_other_lines() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--csv" in readme
    lines = {line.rstrip() for line in readme.splitlines()}
    missing = [line for line in _README_LINES if line.rstrip() not in lines]
    assert not missing, missing
    # the stock row may gain --csv but must keep documenting what it had
    row = [x for x in lines if "`stock`" in x and "--location" in x and "--low" in x]
    assert row, "no README line documents `stock` with --location and --low"


def test_other_commands_still_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("stockroom.cli")
    store = str(_store(tmp_path))
    assert (
        cli.main(["--store", store, "--today", "2024-03-15", "report", "summary"]) == 0
    )
    assert "items     4" in capsys.readouterr().out
