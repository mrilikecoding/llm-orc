"""Ask h: todo/formatting.py with format_todo, and tests/test_formatting.py."""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])


def _format() -> Any:
    return importlib.import_module("todo.formatting").format_todo


def test_open_todo() -> None:
    assert _format()({"id": 1, "text": "a", "done": False}) == "[ ] #1 a"


def test_done_todo_with_a_longer_id_and_spaces_in_text() -> None:
    todo = {"id": 12, "text": "buy milk", "done": True}
    assert _format()(todo) == "[x] #12 buy milk"


def test_function_is_pure() -> None:
    todo = {"id": 3, "text": "c", "done": True}
    before = dict(todo)
    first = _format()(todo)
    assert todo == before
    assert _format()(todo) == first


def test_test_file_exists_and_exercises_the_function() -> None:
    path = _ROOT / "tests" / "test_formatting.py"
    assert path.is_file()
    source = path.read_text(encoding="utf-8")
    names = [
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    assert names
    assert "format_todo" in source
