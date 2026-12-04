"""Ask b: TodoStore.remove(todo_id), the probe's ask 2.

The store file has ids 3, 7, 1 (gaps, not in position order), so a lookup by
list position removes a different todo than a lookup by id.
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


def _texts(path: Path) -> list[str]:
    return [t["text"] for t in json.loads(path.read_text(encoding="utf-8"))]


def test_remove_deletes_the_todo_with_that_id(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    store.remove(7)
    assert _texts(path) == ["a", "c"]


def test_remove_first_by_position_and_last_by_position(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    store.remove(3)
    assert _texts(path) == ["b", "c"]
    store.remove(1)
    assert _texts(path) == ["b"]


def test_remove_unknown_id_raises_keyerror_and_changes_nothing(
    tmp_path: Path,
) -> None:
    store, path = _gappy(tmp_path)
    for missing in (2, 9, 0):
        try:
            store.remove(missing)
        except KeyError:
            pass
        else:
            raise AssertionError(f"no KeyError for unknown id {missing}")
    assert _texts(path) == ["a", "b", "c"]


def test_removing_the_same_id_twice_raises(tmp_path: Path) -> None:
    store, _ = _gappy(tmp_path)
    store.remove(3)
    try:
        store.remove(3)
    except KeyError:
        return
    raise AssertionError("second remove of the same id did not raise KeyError")


def test_existing_methods_still_work(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    assert store.complete(7)["done"] is True
    assert _texts(path) == ["a", "b", "c"]
