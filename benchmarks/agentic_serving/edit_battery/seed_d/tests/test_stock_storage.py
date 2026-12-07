# mypy: ignore-errors
from __future__ import annotations

from pathlib import Path

import pytest
from stock_helpers import make_bin, make_item, make_ledger
from stockroom.errors import InvalidRecordError
from stockroom.storage.files import read_json, write_json
from stockroom.storage.ledger import LedgerStore, ledger_from_dict, ledger_to_dict


def test_json_helpers_round_trip_and_default(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    assert read_json(path, {"a": 1}) == {"a": 1}
    write_json(path, {"b": [1, 2]})
    assert read_json(path, None) == {"b": [1, 2]}
    assert not (tmp_path / "x.json.tmp").exists()


def test_a_ledger_survives_a_save_and_a_load(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "ledger.json")
    original = make_ledger()
    store.save(original)
    assert store.load() == original


def test_the_dict_form_keeps_unposted_movements_unposted() -> None:
    data = ledger_to_dict(make_ledger())
    assert data["moves"][8]["posted"] is None
    assert ledger_from_dict(data).moves[8].posted is None


def test_a_missing_file_is_an_empty_ledger(tmp_path: Path) -> None:
    ledger = LedgerStore(tmp_path / "nothing.json").load()
    assert (ledger.items, ledger.bins, ledger.moves, ledger.counts) == ({}, {}, [], [])


def test_adding_records_validates_them(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "l.json")
    ledger = make_ledger()
    with pytest.raises(ValueError, match="duplicate sku"):
        store.add_item(ledger, make_item())
    with pytest.raises(InvalidRecordError, match="unknown category"):
        store.add_item(ledger, make_item("NEW-1", category="frozen"))
    with pytest.raises(ValueError, match="duplicate bin"):
        store.add_bin(ledger, make_bin("A1"))
    with pytest.raises(InvalidRecordError, match="capacity"):
        store.add_bin(ledger, make_bin("Z9", capacity=0))
