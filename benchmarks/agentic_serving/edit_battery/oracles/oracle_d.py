"""Ask d: TodoStore.list(done=None) filters by done state."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


def _cls() -> Any:
    return importlib.import_module("todo.storage").TodoStore


def _mixed(tmp_path: Path) -> tuple[Any, Path]:
    path = tmp_path / "t.json"
    store = _cls()(path)
    for text in ("a", "b", "c"):
        store.add(text)
    store.complete(2)
    return store, path


def _texts(todos: list[dict[str, Any]]) -> list[str]:
    return [t["text"] for t in todos]


def test_list_without_arguments_returns_every_todo(tmp_path: Path) -> None:
    store, _ = _mixed(tmp_path)
    assert _texts(store.list()) == ["a", "b", "c"]


def test_done_none_returns_every_todo(tmp_path: Path) -> None:
    store, _ = _mixed(tmp_path)
    assert _texts(store.list(done=None)) == ["a", "b", "c"]


def test_done_true_returns_only_done_todos(tmp_path: Path) -> None:
    store, _ = _mixed(tmp_path)
    assert _texts(store.list(done=True)) == ["b"]


def test_done_false_returns_only_open_todos_in_order(tmp_path: Path) -> None:
    store, _ = _mixed(tmp_path)
    assert _texts(store.list(done=False)) == ["a", "c"]


def test_filters_on_an_empty_store(tmp_path: Path) -> None:
    store = _cls()(tmp_path / "t.json")
    assert store.list() == []
    assert store.list(done=True) == []
    assert store.list(done=False) == []


def test_cli_list_still_shows_every_todo(tmp_path: Path, capsys: Any) -> None:
    _, path = _mixed(tmp_path)
    cli = importlib.import_module("todo.cli")
    assert cli.main(["--store", str(path), "list"]) == 0
    out = capsys.readouterr().out
    assert len([line for line in out.splitlines() if line.strip()]) == 3


def test_filtered_list_does_not_change_the_store_file(tmp_path: Path) -> None:
    store, path = _mixed(tmp_path)
    before = path.read_bytes()
    for done in (True, False, None):
        store.list(done=done)
        assert path.read_bytes() == before, done
    assert _texts(_cls()(path).list()) == ["a", "b", "c"]
