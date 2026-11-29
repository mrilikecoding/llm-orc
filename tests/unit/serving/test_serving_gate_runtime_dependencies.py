"""The accept gate's sandbox runs on the serve's own interpreter.

The executor spawns its test runner with ``sys.executable``, so a module the
gate injects into generated tests has to be installed wherever the serve is.
A release installs only ``[project].dependencies``: a module declared for
development alone is present in a checkout and missing in an install, and the
gate then refuses every round whose tests import it ("tests failed to load:
ModuleNotFoundError"), where the same round is accepted from a checkout.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXECUTOR = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_executor.py"


def _injectable_modules() -> set[str]:
    """The names ``accept_executor`` may prepend an import for, read from its
    source (the script is not importable as a package module)."""
    tree = ast.parse(EXECUTOR.read_text())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if targets == ["_INJECTABLE_MODULES"]:
            return {
                str(c.value)
                for c in ast.walk(node.value)
                if isinstance(c, ast.Constant)
            }
    raise AssertionError("_INJECTABLE_MODULES not found in accept_executor.py")


def _runtime_distributions() -> set[str]:
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    return {
        re.split(r"[\s<>=!~\[;]", requirement, maxsplit=1)[0].lower()
        for requirement in project["dependencies"]
    }


def test_modules_the_gate_injects_are_installed_with_a_release() -> None:
    third_party = _injectable_modules() - set(sys.stdlib_module_names)

    assert third_party, "expected at least pytest among the injectable modules"
    assert third_party <= _runtime_distributions()
