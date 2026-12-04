"""Ask f: the CLI 'done <id>' command, using TodoStore.complete."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any


def _mods() -> tuple[Any, Any]:
    return importlib.import_module("todo.storage"), importlib.import_module("todo.cli")


def _two(tmp_path: Path) -> Path:
    """Two todos with ids 7 and 3: position and id do not coincide."""
    path = tmp_path / "t.json"
    todos = [
        {"id": 7, "text": "a", "done": False},
        {"id": 3, "text": "b", "done": False},
    ]
    path.write_text(json.dumps(todos), encoding="utf-8")
    return path


def _done_flags(path: Path) -> list[bool]:
    return [t["done"] for t in _mods()[0].TodoStore(path).list()]


def test_done_marks_the_todo_and_returns_zero(tmp_path: Path) -> None:
    _, cli = _mods()
    path = _two(tmp_path)
    assert cli.main(["--store", str(path), "done", "3"]) == 0
    assert _done_flags(path) == [False, True]


def test_done_goes_through_store_complete_with_an_integer(
    tmp_path: Path, monkeypatch: Any
) -> None:
    storage, cli = _mods()
    path = _two(tmp_path)
    calls: list[Any] = []
    original = storage.TodoStore.complete

    def spy(self: Any, todo_id: Any) -> Any:
        calls.append(todo_id)
        return original(self, todo_id)

    monkeypatch.setattr(storage.TodoStore, "complete", spy)
    assert cli.main(["--store", str(path), "done", "7"]) == 0
    assert calls == [7]
    assert type(calls[0]) is int


def test_done_unknown_id_returns_one_and_changes_nothing(tmp_path: Path) -> None:
    _, cli = _mods()
    path = _two(tmp_path)
    assert cli.main(["--store", str(path), "done", "2"]) == 1
    assert _done_flags(path) == [False, False]


def test_add_and_list_commands_still_work(tmp_path: Path, capsys: Any) -> None:
    _, cli = _mods()
    path = tmp_path / "t.json"
    assert cli.main(["--store", str(path), "add", "write docs"]) == 0
    assert cli.main(["--store", str(path), "list"]) == 0
    out = capsys.readouterr().out
    assert "[ ] #1 write docs" in out
    assert cli.main(["--store", str(path), "done", "1"]) == 0
    assert cli.main(["--store", str(path), "list"]) == 0
    assert "[x] #1 write docs" in capsys.readouterr().out
