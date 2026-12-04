"""Ask j: priority support across storage, CLI and tests (probe ask 6).

Reading taken from the ask: each todo dict has a "priority" key holding "low",
"medium" or "high". The ask does not name the key, so a different key name is
a known false-reject risk, recorded in the battery README.
"""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])


def _mods() -> tuple[Any, Any]:
    return importlib.import_module("todo.storage"), importlib.import_module("todo.cli")


def test_add_defaults_to_medium(tmp_path: Path) -> None:
    store = _mods()[0].TodoStore(tmp_path / "t.json")
    assert store.add("alpha")["priority"] == "medium"


def test_add_takes_a_priority_and_it_is_saved(tmp_path: Path) -> None:
    storage, _ = _mods()
    path = tmp_path / "t.json"
    store = storage.TodoStore(path)
    assert store.add("alpha", priority="high")["priority"] == "high"
    store.add("beta", priority="low")
    store.add("gamma")
    got = {t["text"]: t["priority"] for t in storage.TodoStore(path).list()}
    assert got == {"alpha": "high", "beta": "low", "gamma": "medium"}


def test_cli_add_accepts_priority_and_list_shows_it(
    tmp_path: Path, capsys: Any
) -> None:
    _, cli = _mods()
    path = str(tmp_path / "t.json")
    assert cli.main(["--store", path, "add", "--priority", "high", "alpha"]) == 0
    assert cli.main(["--store", path, "add", "beta"]) == 0
    assert cli.main(["--store", path, "add", "gamma", "--priority", "low"]) == 0
    capsys.readouterr()
    assert cli.main(["--store", path, "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    by_text = {
        word: line
        for line in lines
        for word in ("alpha", "beta", "gamma")
        if word in line
    }
    assert "high" in by_text["alpha"]
    assert "medium" in by_text["beta"]
    assert "low" in by_text["gamma"]


def test_existing_behaviour_is_intact(tmp_path: Path, capsys: Any) -> None:
    storage, cli = _mods()
    store = storage.TodoStore(tmp_path / "t.json")
    assert store.add("alpha")["id"] == 1
    assert store.complete(1)["done"] is True
    assert cli.main(["--store", str(tmp_path / "u.json"), "add", "x"]) == 0
    capsys.readouterr()


def test_tests_in_the_repo_cover_priority() -> None:
    mentions = 0
    for path in (_ROOT / "tests").glob("test_*.py"):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                if "priority" in (ast.get_source_segment(source, node) or ""):
                    mentions += 1
    assert mentions >= 1
