#!/usr/bin/env python3
"""write-tests prune node: drop the generated tests that contradict the
existing code, before the real run.

For a tests-only ask the workspace code is the ground truth, so a generated
test that fails against it is the test's mistake (recorded: invented
validation, exact float equality, a wrong exception type). This node reads
the probe run's verdict and emits the contract for the REAL run: the same
tests minus the failing ones. The real run still has to pass them against
unchanged code, and the adequacy judge still judges only the survivors.

Drops happen only when every condition holds; otherwise the gather contract
passes through unchanged and the real run refuses exactly as it would
without this node:

1. the probe ran tests, at least one failed and at least one survived;
2. every failure is a named top-level ``def test_*`` function (not a class
   case, a load failure, a timeout, the budget or the isolation cap);
3. no failure is an unprovided fixture, which did not contradict the code;
4. the test source parses;
5. no dropped name is mentioned outside its own definition (a ``__main__``
   guard or another test calling it would raise NameError in the shipped
   file, and the sandbox never runs such code).

A dropped function goes with its decorators, the comment lines directly
above it (column 0, no blank line between) and the blank lines above those.
Imports, helpers, module-level statements and every other comment stay byte
for byte.

Emits JSON: {requirement, code, tests, workspace, workspace_root_rule,
target_file, held, dropped_tests}
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import ast
import json
import sys

from _helpers import deps as _deps
from _helpers import payload as _payload
from _helpers import response as _response


def _parsed(deps: dict[str, object], name: str) -> dict[str, object]:
    try:
        parsed = json.loads(_response(deps.get(name, {})))
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _string_list(value: object) -> list[str]:
    return (
        [item for item in value if isinstance(item, str)]
        if isinstance(value, list)
        else []
    )


def _top_level_tests(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]


def _without(tests: str, tree: ast.Module, names: set[str]) -> str:
    """``tests`` with each named top-level function cut out line by line:
    its decorators, the column-0 comment lines directly above it, and the
    blank lines above those, so the survivors keep the spacing they had
    (and a cut last function leaves no blank tail)."""
    lines = tests.split("\n")
    cut: set[int] = set()
    for node in _top_level_tests(tree):
        if node.name in names:
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            while first > 1 and lines[first - 2].startswith("#"):
                first -= 1
            while first > 1 and not lines[first - 2].strip():
                first -= 1
            cut.update(range(first, (node.end_lineno or node.lineno) + 1))
    return "\n".join(line for i, line in enumerate(lines, 1) if i not in cut)


def _mentions_outside(tree: ast.Module, names: set[str]) -> bool:
    """Whether any top-level statement other than the named test functions
    refers to one of ``names``."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name in names
        ):
            continue
        if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(node)):
            return True
    return False


def _pruned(probe: dict[str, object]) -> tuple[str, list[str]] | None:
    """(tests without the failing ones, their names), or ``None`` when any
    condition for dropping fails."""
    failed = _string_list(probe.get("failed_tests"))
    tests = probe.get("tests")
    n_tests = probe.get("n_tests")
    if probe.get("tests_pass") is not False or not failed or not isinstance(tests, str):
        return None
    if not isinstance(n_tests, int) or n_tests <= 0:
        return None
    if probe.get("failures_unattributed") or probe.get("fixtures_unprovided"):
        return None
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return None
    defined = {node.name for node in _top_level_tests(tree)}
    if not set(failed) <= defined or not defined - set(failed):
        return None
    if _mentions_outside(tree, set(failed)):
        return None
    return _without(tests, tree, set(failed)), list(dict.fromkeys(failed))


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    deps = _deps(payload)
    gather = _parsed(deps, "gather")
    contract: dict[str, object] = {
        "requirement": gather.get("requirement", ""),
        "code": "",
        "tests": gather.get("tests", ""),
        "workspace": gather.get("workspace", {}),
        "workspace_root_rule": gather.get("workspace_root_rule", "none"),
        "target_file": "",
        "held": False,
        "dropped_tests": [],
    }
    pruned = _pruned(_parsed(deps, "probe"))
    if pruned is not None:
        contract["tests"], contract["dropped_tests"] = pruned
    print(json.dumps(contract))


if __name__ == "__main__":
    main()
