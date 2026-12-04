"""Ask i: TodoStore.clear_done() and the CLI 'clear' command."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any


def _mods() -> tuple[Any, Any]:
    return importlib.import_module("todo.storage"), importlib.import_module("todo.cli")


def _four(tmp_path: Path) -> Path:
    path = tmp_path / "t.json"
    store = _mods()[0].TodoStore(path)
    for text in ("a", "b", "c"):
        store.add(text)
    store.complete(1)
    store.complete(3)
    return path


def _texts(path: Path) -> list[str]:
    return [t["text"] for t in _mods()[0].TodoStore(path).list()]


def test_clear_done_returns_the_count_and_keeps_open_todos(tmp_path: Path) -> None:
    path = _four(tmp_path)
    store = _mods()[0].TodoStore(path)
    assert store.clear_done() == 2
    assert _texts(path) == ["b"]


def test_clear_done_twice_and_with_nothing_done(tmp_path: Path) -> None:
    path = _four(tmp_path)
    store = _mods()[0].TodoStore(path)
    store.clear_done()
    assert store.clear_done() == 0
    assert _texts(path) == ["b"]


def test_cli_clear_calls_clear_done_and_prints_the_count(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    storage, cli = _mods()
    path = _four(tmp_path)
    calls: list[int] = []
    original = storage.TodoStore.clear_done

    def spy(self: Any) -> Any:
        calls.append(1)
        return original(self)

    monkeypatch.setattr(storage.TodoStore, "clear_done", spy)
    assert cli.main(["--store", str(path), "clear"]) == 0
    assert len(calls) == 1
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "cleared 2" in lines
    assert _texts(path) == ["b"]


def test_other_cli_commands_still_work(tmp_path: Path, capsys: Any) -> None:
    _, cli = _mods()
    path = tmp_path / "t.json"
    assert cli.main(["--store", str(path), "add", "x"]) == 0
    assert cli.main(["--store", str(path), "list"]) == 0
    assert "[ ] #1 x" in capsys.readouterr().out


def _store_with(tmp_path: Path, flags: list[bool]) -> tuple[Any, Path]:
    path = tmp_path / "t.json"
    todos = [
        {"id": n + 1, "text": f"t{n}", "done": done} for n, done in enumerate(flags)
    ]
    path.write_text(json.dumps(todos), encoding="utf-8")
    return _mods()[0].TodoStore(path), path


def test_adjacent_done_todos_are_all_deleted(tmp_path: Path) -> None:
    store, path = _store_with(tmp_path, [True, True, False, True, True, True])
    assert store.clear_done() == 5
    assert _texts(path) == ["t2"]


def test_every_todo_done_empties_the_store(tmp_path: Path) -> None:
    store, path = _store_with(tmp_path, [True, True, True])
    assert store.clear_done() == 3
    assert _texts(path) == []


def test_cli_clear_with_adjacent_done_todos(tmp_path: Path, capsys: Any) -> None:
    _, path = _store_with(tmp_path, [False, True, True, True])
    assert _mods()[1].main(["--store", str(path), "clear"]) == 0
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert "cleared 3" in lines
    assert _texts(path) == ["t0"]
