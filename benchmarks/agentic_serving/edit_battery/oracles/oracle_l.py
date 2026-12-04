"""Ask l: extract TodoStore._find(self, todos, todo_id) and use it in complete."""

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


def _methods() -> dict[str, ast.FunctionDef]:
    tree = ast.parse((_ROOT / "todo" / "storage.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TodoStore":
            return {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
    return {}


def test_find_is_a_method_with_the_stated_shape() -> None:
    methods = _methods()
    assert "_find" in methods
    assert len(methods["_find"].args.args) == 3


def test_complete_calls_find() -> None:
    complete = _methods()["complete"]
    calls = [
        n
        for n in ast.walk(complete)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "_find"
    ]
    assert calls


def test_complete_has_no_lookup_of_its_own() -> None:
    # A loop or a comprehension in complete is a second copy of the lookup.
    complete = _methods()["complete"]
    banned = (
        ast.For,
        ast.While,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    )
    assert not [n for n in ast.walk(complete) if isinstance(n, banned)]


def test_find_returns_the_matching_todo_from_the_list(tmp_path: Path) -> None:
    store = _cls()(tmp_path / "t.json")
    todos = [{"id": 3, "text": "a"}, {"id": 7, "text": "b"}, {"id": 1, "text": "c"}]
    assert store._find(todos, 7) is todos[1]
    assert store._find(todos, 1) is todos[2]


def test_find_raises_keyerror_when_missing(tmp_path: Path) -> None:
    store = _cls()(tmp_path / "t.json")
    try:
        store._find([{"id": 3}, {"id": 7}, {"id": 1}], 2)
    except KeyError:
        return
    raise AssertionError("no KeyError for a missing id")


def test_complete_behaves_as_before(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    rows = [{"id": i, "text": t, "done": False} for i, t in [(3, "a"), (7, "b")]]
    path.write_text(json.dumps(rows), encoding="utf-8")
    store = _cls()(path)
    result = store.complete(7)
    assert result["id"] == 7
    assert result["done"] is True
    assert [t["done"] for t in _cls()(path).list()] == [False, True]
    try:
        store.complete(2)
    except KeyError:
        return
    raise AssertionError("no KeyError for an unknown id")
