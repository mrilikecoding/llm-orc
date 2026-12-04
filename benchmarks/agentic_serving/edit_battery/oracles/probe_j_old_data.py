"""Probe for ask j (not part of its verdict): a store file from before priority.

The ask says only that the default is medium, so a solution that crashes on a
store file written before priority existed is not wrong by the ask. The scorer
runs this probe apart and records the result as ``old_data``. Either reading is
accepted as "works": old todos treated as medium, or shown with no priority.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any


def _mods() -> tuple[Any, Any]:
    return importlib.import_module("todo.storage"), importlib.import_module("todo.cli")


def test_a_store_file_from_before_priority_existed_still_works(
    tmp_path: Path, capsys: Any
) -> None:
    storage, cli = _mods()
    path = tmp_path / "old.json"
    old = [{"id": 1, "text": "oldie", "done": False}]
    path.write_text(json.dumps(old), encoding="utf-8")
    store = storage.TodoStore(path)
    assert [t["text"] for t in store.list()] == ["oldie"]
    assert cli.main(["--store", str(path), "list"]) == 0
    assert "oldie" in capsys.readouterr().out
    assert cli.main(["--store", str(path), "add", "--priority", "low", "fresh"]) == 0
    assert [t["text"] for t in storage.TodoStore(path).list()] == ["oldie", "fresh"]
