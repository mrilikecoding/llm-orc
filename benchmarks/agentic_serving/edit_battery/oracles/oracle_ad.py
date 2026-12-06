"""Ask ad: ``loans --csv``, through the core writer, the CLI and the README.

Checked through the command line only, so the option may be threaded through
the export module or written in the command. A member name and a book title that
hold a comma and a quotation mark catch a writer that joins fields by hand. The
filters of the command still apply, and the table stays the default.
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
_NAMES = ["Smith, Jo", 'Ada "AJ" Lovelace', "Birch"]
_TITLES = ['The "Best" Book, Vol. 2', "Plain Title", "Semi; Colon | Bar"]
# every README line except the one about the loans command, which may change but
# must keep its existing options (checked apart)
_README_LINES = (
    "# lending",
    "A small library lending toolkit. Books, members, loans and holds are stored in",
    "one JSON file; fines are whole cents inside the code and dollars on screen.",
    "## Lending rules",
    "- The rules live in `lending/policy.json`: loan length and fine per day by",
    "  member kind (`adult`, `junior`, `senior`), the number of books a member may",
    "  have out, and how often a loan may be renewed.",
    "- A member may have at most five books out at once.",
    "- A loan can be renewed twice, for 14 days each time, unless someone has a hold",
    "  on the book.",
    "- A book is late the day after its due date. Each day late costs the member's",
    "  daily rate, counted until the book comes back (or until today if it is still",
    "  out).",
    "- A book that is out cannot be borrowed by someone else, but anyone may place a",
    "  hold on it.",
    "## Command line",
    "```sh",
    "python -m lending.cli --store library.json <command>",
    "```",
    "The store defaults to `$LENDING_STORE`, then `library.json`. `--today DATE`",
    "makes every command behave as if it were that date.",
    "| Command | What it does |",
    "|---------|--------------|",
    "| `add-book ID TITLE --author NAME --year YEAR` | add a book "
    "(`--genre`, `--price`, `--tag`) |",
    "| `add-member ID NAME` | register a member (`--kind`) |",
    "| `checkout BOOK MEMBER` | lend a book |",
    "| `return BOOK` | take a book back and show any fine |",
    "| `renew BOOK` | extend a loan |",
    "| `hold BOOK MEMBER` | place a hold on a book |",
    "| `overdue` | list overdue loans with days late and fine |",
    "| `fines` | list what each member owes |",
    "| `search TEXT` | find books by title, author or tag (`--available`) |",
    "| `report KIND` | `summary`, `circulation`, `popular`, `genres`, "
    "`holds` or `owing` |",
    "| `export PATH` | write the catalog to a CSV file |",
    "## Layout",
    "- `lending/models.py`: `Book`, `Member`, `Loan`, `Hold`, `Library`",
    "- `lending/policy.py`, `fines.py`, `limits.py`: the rules and what they cost",
    "- `lending/circulation.py`, `inventory.py`: borrowing, returning, holds",
    "- `lending/catalog.py`: searching and arranging books",
    "- `lending/stats.py`: every statistic and report",
    "- `lending/storage/`: the JSON file",
    "- `lending/output/`: text tables and CSV",
    "- `lending/cli.py`: the command line",
    "## Tests",
    "```sh",
    "python -m pytest",
    "```",
)


def _store(tmp_path: Path) -> Path:
    models = importlib.import_module("lending.models")
    library = models.Library()
    for number, (name, title) in enumerate(zip(_NAMES, _TITLES, strict=True), 1):
        member_id, book_id = f"M{number:03d}", f"B{number:03d}"
        library.members[member_id] = models.Member(member_id, name)
        library.books[book_id] = models.Book(
            book_id, title, "Au Thor", "misc", 2000, 1000
        )
        library.loans.append(
            models.Loan(
                number, book_id, member_id, date(2024, 3, 1), date(2024, 3, number + 9)
            )
        )
    # a fourth loan that has come back: it must never be listed
    library.books["B004"] = models.Book("B004", "Gone", "Au Thor", "misc", 2000, 1000)
    library.loans.append(
        models.Loan(
            4, "B004", "M001", date(2024, 2, 1), date(2024, 2, 22), date(2024, 2, 5)
        )
    )
    path = tmp_path / "lib.json"
    importlib.import_module("lending.storage.library").LibraryStore(path).save(library)
    return path


def _run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    *args: str,
    today: str = "2024-03-15",
) -> str:
    cli = importlib.import_module("lending.cli")
    argv = ["--store", str(_store(tmp_path)), "--today", today, "loans", *args]
    capsys.readouterr()
    assert cli.main(argv) == 0
    return str(capsys.readouterr().out)


def _rows(text: str) -> list[list[str]]:
    return [r for r in csv.reader(io.StringIO(text)) if r]


def test_csv_has_a_header_and_one_quoted_row_per_open_loan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(_run(tmp_path, capsys, "--csv"))
    assert rows[0] == ["member", "title", "due"]
    assert rows[1:] == [
        ["Smith, Jo", 'The "Best" Book, Vol. 2', "2024-03-10"],
        ['Ada "AJ" Lovelace', "Plain Title", "2024-03-11"],
        ["Birch", "Semi; Colon | Bar", "2024-03-12"],
    ]
    assert all(len(r) == 3 for r in rows)


def test_the_filters_still_apply_to_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one = _rows(_run(tmp_path, capsys, "--csv", "--member", "M003"))
    assert [r[0] for r in one[1:]] == ["Birch"]
    late = _rows(_run(tmp_path, capsys, "--csv", "--overdue", today="2024-03-11"))
    assert [r[0] for r in late[1:]] == ["Smith, Jo"]


def test_no_loans_gives_just_the_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(_run(tmp_path, capsys, "--csv", "--member", "M404"))
    assert rows == [["member", "title", "due"]]


def test_the_table_is_still_the_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run(tmp_path, capsys)
    lines = out.splitlines()
    assert lines[0].split() == ["member", "title", "due"]
    assert "Plain Title" in out
    assert "Gone" not in out
    assert "member,title,due" not in out
    assert len(lines) == 4


def test_the_readme_documents_the_option_and_keeps_its_other_lines() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--csv" in readme
    lines = {line.rstrip() for line in readme.splitlines()}
    missing = [line for line in _README_LINES if line.rstrip() not in lines]
    assert not missing, missing
    # the loans row may gain --csv but must keep documenting what it had
    row = [x for x in lines if "`loans`" in x and "--member" in x and "--overdue" in x]
    assert row, "no README line documents `loans` with --member and --overdue"


def test_other_commands_still_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("lending.cli")
    store = str(_store(tmp_path))
    assert cli.main(["--store", store, "--today", "2024-03-15", "overdue"]) == 0
    assert "Plain Title" in capsys.readouterr().out
