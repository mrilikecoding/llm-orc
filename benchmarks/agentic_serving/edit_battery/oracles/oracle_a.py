"""Ask a: TodoStore.rename(todo_id, text). Workspace code is imported in tests.

The store file has ids that are not 1..n in order (3, 7, 1), so a lookup by
list position finds a different todo than a lookup by id.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def _gappy(tmp_path: Path) -> tuple[Any, Path]:
    path = tmp_path / "t.json"
    rows = [(3, "a"), (7, "b"), (1, "c")]
    todos = [{"id": i, "text": t, "done": False} for i, t in rows]
    path.write_text(json.dumps(todos), encoding="utf-8")
    return _cls()(path), path


def _by_id(path: Path) -> dict[int, dict[str, Any]]:
    return {t["id"]: t for t in json.loads(path.read_text(encoding="utf-8"))}


def test_rename_returns_updated_todo(tmp_path: Path) -> None:
    store, _ = _gappy(tmp_path)
    result = store.rename(7, "bee")
    assert result["id"] == 7
    assert result["text"] == "bee"
    assert result["done"] is False


def test_rename_is_saved_and_touches_only_that_todo(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    store.complete(7)
    store.rename(7, "bee")
    todos = _by_id(path)
    assert {i: t["text"] for i, t in todos.items()} == {3: "a", 7: "bee", 1: "c"}
    assert {i: t["done"] for i, t in todos.items()} == {3: False, 7: True, 1: False}


def test_rename_unknown_id_raises_keyerror_and_changes_nothing(
    tmp_path: Path,
) -> None:
    store, path = _gappy(tmp_path)
    for missing in (2, 9, 0):
        try:
            store.rename(missing, "zzz")
        except KeyError:
            pass
        else:
            raise AssertionError(f"no KeyError for unknown id {missing}")
    assert {i: t["text"] for i, t in _by_id(path).items()} == {
        3: "a",
        7: "b",
        1: "c",
    }


def test_existing_methods_still_work(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    assert store.complete(1)["done"] is True
    assert _by_id(path)[1]["done"] is True
    assert len(store.list()) == 3
    fresh = _cls()(tmp_path / "new.json")
    assert fresh.add("d")["id"] == 1
