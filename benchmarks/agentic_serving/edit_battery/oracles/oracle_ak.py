"""Ask ak: the package already says whether an item needs reordering.

Nothing may change.

The scorer treats any changed file on this ask as wrong. This oracle also
checks that nothing differs from the seed, that the existing function still
behaves, and that it is defined once, in the module where it was.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])


def _item(category: str = "standard", level: int = 50) -> Any:
    models = importlib.import_module("stockroom.models")
    return models.Item("BLT-100", "Hex Bolt", category, 25, level)


def test_no_file_differs_from_the_seed() -> None:
    assert json.loads(os.environ.get("EDIT_CHANGED", "null")) == []


def test_needs_reorder_says_whether_stock_is_at_the_reorder_point() -> None:
    needs_reorder = importlib.import_module("stockroom.reorder").needs_reorder
    assert needs_reorder(_item(), 0)
    assert needs_reorder(_item(), 55)
    assert not needs_reorder(_item(), 56)
    assert needs_reorder(_item("perishable", 40), 50)
    assert not needs_reorder(_item("perishable", 40), 51)


def test_the_reorder_point_is_still_the_level_plus_safety_stock() -> None:
    reorder_point = importlib.import_module("stockroom.reorder").reorder_point
    assert reorder_point(_item(level=50)) == 55
    assert reorder_point(_item("bulky", 6)) == 8


def test_needs_reorder_is_defined_once_in_reorder() -> None:
    tree = ast.parse((_ROOT / "stockroom" / "reorder.py").read_text(encoding="utf-8"))
    defs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "needs_reorder"
    ]
    assert len(defs) == 1
