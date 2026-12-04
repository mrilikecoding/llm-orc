"""Ask n: a console script ``todo = "todo.cli:main"`` in pyproject.toml.

The file is parsed with tomllib, so any spelling of the same data passes (a
``[project.scripts]`` table anywhere, an inline table, a dotted key). Every
setting the seed had must still be there with the same value. No workspace
Python is imported.
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_SEED: dict[str, Any] = {
    "project": {
        "name": "todo-cli",
        "version": "0.1.0",
        "requires-python": ">=3.11",
    },
    "tool": {
        "pytest": {"ini_options": {"testpaths": ["tests"], "pythonpath": ["."]}},
    },
}


def _data() -> dict[str, Any]:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def _contains(whole: Any, part: Any) -> bool:
    if isinstance(part, dict):
        return isinstance(whole, dict) and all(
            k in whole and _contains(whole[k], v) for k, v in part.items()
        )
    return bool(whole == part)


def test_the_file_parses_and_has_the_script() -> None:
    scripts = _data()["project"]["scripts"]
    assert scripts["todo"] == "todo.cli:main"


def test_the_script_table_has_nothing_wrong_in_it() -> None:
    assert set(_data()["project"]["scripts"]) == {"todo"}


def test_every_original_setting_is_kept() -> None:
    assert _contains(_data(), _SEED)


def test_only_pyproject_changed() -> None:
    assert json.loads(os.environ["EDIT_CHANGED"]) == ["pyproject.toml"]
