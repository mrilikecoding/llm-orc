# mypy: ignore-errors
from __future__ import annotations

import json
from pathlib import Path

import pytest
from lend_helpers import make_book, make_library, make_member
from lending.errors import InvalidRecordError
from lending.models import Library
from lending.storage.files import read_json, write_json
from lending.storage.library import (
    LibraryStore,
    library_from_dict,
    library_to_dict,
)
from lending.validation import validate_book, validate_member, validate_price


def test_a_missing_file_reads_as_the_default(tmp_path: Path) -> None:
    assert read_json(tmp_path / "none.json", {"x": 1}) == {"x": 1}


def test_write_json_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "data.json"
    write_json(target, {"b": 2, "a": 1})
    assert json.loads(target.read_text()) == {"a": 1, "b": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]


def test_a_library_survives_a_round_trip() -> None:
    library = make_library()
    again = library_from_dict(library_to_dict(library))
    assert again == library


def test_the_store_saves_and_loads(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path / "lib.json")
    assert store.load() == Library()
    library = make_library()
    store.save(library)
    assert store.load() == library


def test_the_store_refuses_duplicate_ids(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path / "lib.json")
    library = Library()
    store.add_book(library, make_book())
    store.add_member(library, make_member())
    with pytest.raises(ValueError, match="duplicate book id"):
        store.add_book(library, make_book())
    with pytest.raises(ValueError, match="duplicate member id"):
        store.add_member(library, make_member())


def test_validation_collects_every_problem() -> None:
    with pytest.raises(InvalidRecordError, match="title is empty; price is negative"):
        validate_book(make_book(title=" ", price_cents=-5))
    with pytest.raises(InvalidRecordError, match="unknown member kind"):
        validate_member(make_member(kind="wizard"))
    assert validate_book(make_book()).title == "Dune"
    assert validate_price(0) == 0
    with pytest.raises(InvalidRecordError):
        validate_price(-1)
