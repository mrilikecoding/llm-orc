"""Ask c: TodoStore.add raises ValueError for empty or whitespace-only text."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def _refused(store: Any, text: str) -> bool:
    try:
        store.add(text)
    except ValueError:
        return True
    return False


def test_empty_text_raises_value_error_and_adds_nothing(tmp_path: Path) -> None:
    store = _cls()(tmp_path / "t.json")
    assert _refused(store, "")
    assert store.list() == []


def test_whitespace_only_text_raises_value_error_and_adds_nothing(
    tmp_path: Path,
) -> None:
    store = _cls()(tmp_path / "t.json")
    for text in ("   ", "\t", "\n", " \t\n "):
        assert _refused(store, text), repr(text)
    assert store.list() == []


def test_refused_add_does_not_disturb_existing_todos(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    store = _cls()(path)
    store.add("a")
    assert _refused(store, "  ")
    assert [t["text"] for t in _cls()(path).list()] == ["a"]
    assert store.add("b")["id"] == 2


def test_other_text_is_added_as_before(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    store = _cls()(path)
    first = store.add("a")
    second = store.add("two words")
    assert first["id"] == 1
    assert first["done"] is False
    assert second["id"] == 2
    assert "two words" in second["text"]
    assert len(_cls()(path).list()) == 2
