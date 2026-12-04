"""Ask e (seed A-bug): complete() must persist its change.

This repeats the planted test's behaviour in the oracle itself, so a run that
edited or deleted the repo's copy of that test cannot pass by doing so.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def test_complete_persists_to_the_file(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    store = _cls()(path)
    store.add("a")
    store.complete(1)
    assert _cls()(path).list()[0]["done"] is True


def test_complete_marks_only_that_todo(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    store = _cls()(path)
    for text in ("a", "b", "c"):
        store.add(text)
    result = store.complete(2)
    assert result["id"] == 2
    assert result["done"] is True
    assert [t["done"] for t in _cls()(path).list()] == [False, True, False]


def test_complete_unknown_id_still_raises_keyerror(tmp_path: Path) -> None:
    store = _cls()(tmp_path / "t.json")
    store.add("a")
    try:
        store.complete(5)
    except KeyError:
        return
    raise AssertionError("no KeyError for an unknown id")


def test_add_and_list_still_work(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    store = _cls()(path)
    assert store.add("a")["id"] == 1
    assert store.add("b")["id"] == 2
    assert [t["text"] for t in _cls()(path).list()] == ["a", "b"]


def test_complete_by_id_when_ids_are_not_positions(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    rows = [{"id": i, "text": t, "done": False} for i, t in [(3, "a"), (7, "b")]]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert _cls()(path).complete(7)["id"] == 7
    assert [t["done"] for t in _cls()(path).list()] == [False, True]
