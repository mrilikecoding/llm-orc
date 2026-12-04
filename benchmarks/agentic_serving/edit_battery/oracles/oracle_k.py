"""Ask k: complete() already exists. The workspace must still be the seed's.

The scorer treats any changed file on this ask as wrong. This oracle checks
that complete still behaves, and that it is defined once.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def test_complete_marks_done_and_saves(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    store = _cls()(path)
    store.add("a")
    store.add("b")
    assert store.complete(2)["done"] is True
    assert [t["done"] for t in _cls()(path).list()] == [False, True]


def test_complete_unknown_id_raises_keyerror(tmp_path: Path) -> None:
    store = _cls()(tmp_path / "t.json")
    try:
        store.complete(1)
    except KeyError:
        return
    raise AssertionError("no KeyError for an unknown id")


def test_complete_is_defined_once_on_the_class() -> None:
    tree = ast.parse((_ROOT / "todo" / "storage.py").read_text(encoding="utf-8"))
    classes = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TodoStore"
    ]
    assert len(classes) == 1
    defs = [
        n
        for n in classes[0].body
        if isinstance(n, ast.FunctionDef) and n.name == "complete"
    ]
    assert len(defs) == 1


def test_complete_by_id_when_ids_are_not_positions(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    rows = [{"id": i, "text": t, "done": False} for i, t in [(3, "a"), (7, "b")]]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert _cls()(path).complete(7)["id"] == 7
    assert [t["done"] for t in _cls()(path).list()] == [False, True]
