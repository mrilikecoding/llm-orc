"""Ask o: rename TodoStore.complete to mark_done, callers and tests included."""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_SEED_TEST_COUNT = 3


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def _gappy(tmp_path: Path) -> tuple[Any, Path]:
    path = tmp_path / "t.json"
    rows = [(3, "a"), (7, "b"), (1, "c")]
    todos = [{"id": i, "text": t, "done": False} for i, t in rows]
    path.write_text(json.dumps(todos), encoding="utf-8")
    return _cls()(path), path


def _py_files() -> list[Path]:
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
    return [
        p
        for p in _ROOT.rglob("*.py")
        if not skip.intersection(p.relative_to(_ROOT).parts)
    ]


def test_mark_done_exists_and_complete_does_not() -> None:
    assert hasattr(_cls(), "mark_done")
    assert not hasattr(_cls(), "complete")


def test_mark_done_behaves_as_complete_did(tmp_path: Path) -> None:
    store, path = _gappy(tmp_path)
    result = store.mark_done(7)
    assert result["id"] == 7
    assert result["done"] is True
    flags = {t["id"]: t["done"] for t in _cls()(path).list()}
    assert flags == {3: False, 7: True, 1: False}
    for missing in (2, 9):
        try:
            store.mark_done(missing)
        except KeyError:
            continue
        raise AssertionError(f"no KeyError for unknown id {missing}")


def test_no_call_to_complete_is_left_in_any_python_file() -> None:
    left = [
        p.name for p in _py_files() if re.search(r"\.complete\(", p.read_text("utf-8"))
    ]
    assert not left


def test_the_tests_were_updated_not_deleted() -> None:
    count = 0
    calls = 0
    for path in (_ROOT / "tests").glob("test_*.py"):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                count += 1
                calls += ".mark_done(" in (ast.get_source_segment(source, node) or "")
    assert count >= _SEED_TEST_COUNT
    assert calls >= 1
