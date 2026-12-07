"""Ask ai (seed D-bug): a bin refuses a lot that is bigger than the space left.

The bug is one expression in capacity.can_store. This file checks the rule at
the function, through receive and through the command line, so a patch that
works around it in one caller fails, and so does an edit to the repo's own
copy of the failing test or to the default capacity in the policy file.
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

DAY = date(2024, 6, 1)


def _ledger(units: int) -> Any:
    models = importlib.import_module("stockroom.models")
    ledger = models.Ledger()
    ledger.items["BLT-100"] = models.Item("BLT-100", "Hex Bolt", "standard", 25, 5)
    ledger.bins["A1"] = models.Bin("A1", "A", 100)
    if units:
        ledger.moves.append(
            models.Movement(1, "BLT-100", "receive", units, DAY, "A1", DAY)
        )
    return ledger


def test_a_lot_fits_only_when_it_fits_in_the_space_left() -> None:
    can_store = importlib.import_module("stockroom.capacity").can_store
    assert can_store(0, 10, 100)
    assert can_store(50, 50, 100)
    assert can_store(0, 100, 100)
    assert not can_store(60, 50, 100)
    assert not can_store(99, 2, 100)
    assert not can_store(100, 1, 100)
    assert not can_store(0, 101, 100)
    assert can_store(0, 1, 1)
    assert not can_store(1, 1, 1)


def test_the_default_capacity_in_the_policy_file_is_still_one_hundred() -> None:
    assert importlib.import_module("stockroom.policy").default_capacity() == 100


def test_room_left_is_unchanged() -> None:
    room_left = importlib.import_module("stockroom.capacity").room_left
    assert [room_left(n, 100) for n in (0, 40, 100, 130)] == [100, 60, 0, 0]


def test_receive_refuses_a_lot_that_does_not_fit() -> None:
    movements = importlib.import_module("stockroom.movements")
    errors = importlib.import_module("stockroom.errors")
    ledger = _ledger(60)
    with pytest.raises(errors.CapacityExceededError):
        movements.receive(ledger, "BLT-100", 50, "A1", DAY)
    assert len(ledger.moves) == 1


def test_receive_takes_a_lot_that_fills_the_bin_exactly_and_no_more() -> None:
    movements = importlib.import_module("stockroom.movements")
    errors = importlib.import_module("stockroom.errors")
    ledger = _ledger(60)
    assert movements.receive(ledger, "BLT-100", 40, "A1", DAY).quantity == 40
    with pytest.raises(errors.CapacityExceededError):
        movements.receive(ledger, "BLT-100", 1, "A1", DAY)


def _store(tmp_path: Path, units: int) -> Path:
    path = tmp_path / f"ledger-{units}.json"
    importlib.import_module("stockroom.storage.ledger").LedgerStore(path).save(
        _ledger(units)
    )
    return path


def test_the_receive_command_follows_the_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("stockroom.cli")
    store = _store(tmp_path, 60)
    base = ["--store", str(store), "--today", "2024-06-01"]
    assert cli.main([*base, "receive", "BLT-100", "50", "A1"]) == 1
    capsys.readouterr()
    saved = importlib.import_module("stockroom.storage.ledger").LedgerStore(store)
    assert len(saved.load().moves) == 1
    assert cli.main([*base, "receive", "BLT-100", "40", "A1"]) == 0
    assert "received 40 Hex Bolt into A1" in capsys.readouterr().out
