"""Ask g: TodoStore.remove plus tests in tests/test_storage.py (probe ask 1).

Behaviour is checked on a store file with ids 3, 7, 1, so a lookup by list
position fails. The test file must keep the three original tests and use
``.remove(`` somewhere outside them (in a test, a helper or a fixture).
"""

from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_ORIGINAL_TESTS = {
    "test_add_assigns_incrementing_ids",
    "test_list_returns_added_todos",
    "test_complete_marks_done",
}


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def _gappy(tmp_path: Path) -> tuple[Any, Path]:
    path = tmp_path / "t.json"
    rows = [(3, "a"), (7, "b"), (1, "c")]
    todos = [{"id": i, "text": t, "done": False} for i, t in rows]
    path.write_text(json.dumps(todos), encoding="utf-8")
    return _cls()(path), path


def _functions(path: Path) -> dict[str, str]:
    source = path.read_text(encoding="utf-8")
    found: dict[str, str] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef):
            found[node.name] = ast.get_source_segment(source, node) or ""
    return found


def test_remove_deletes_that_todo_and_saves(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    store.remove(7)
    assert [t["text"] for t in _cls()(path).list()] == ["a", "c"]


def test_remove_unknown_id_raises_keyerror(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    for missing in (2, 9):
        try:
            store.remove(missing)
        except KeyError:
            pass
        else:
            raise AssertionError(f"no KeyError for unknown id {missing}")
    assert [t["text"] for t in store.list()] == ["a", "b", "c"]


def test_original_tests_are_still_in_the_test_file() -> None:
    names = set(_functions(_ROOT / "tests" / "test_storage.py"))
    assert _ORIGINAL_TESTS <= names


def test_test_file_uses_remove_outside_the_original_tests() -> None:
    found = _functions(_ROOT / "tests" / "test_storage.py")
    others = [src for name, src in found.items() if name not in _ORIGINAL_TESTS]
    assert any(".remove(" in src for src in others)
