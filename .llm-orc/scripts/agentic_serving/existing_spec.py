#!/usr/bin/env python3
"""build-round head node: a failing test the workspace already has is the spec.

On a fix-led turn ("fix the bug in buggy.py") the ask rarely says what the
bug is, and a test-writer asked to invent a spec invents one the workspace's
own tests may contradict. When the target's test file (``test_<stem>.py``,
beside the target or under ``tests/``) is in view in full and at least one
of its tests FAILS against the target as the workspace has it, that file is
the spec: this node composes the held-round input (the turn, the red report,
and the file under the HELD TESTS marker) and route_round sends round 1 to
the code-only held round, so no tests are generated. The gate's sandbox run
of that file is the spec the code-writer builds against and a pre-check;
the client's pytest run after the write is the judge.

A file is held only in a shape the gate's runner judges as pytest would,
apart from state shared between tests (each test runs in its own process
here, pytest runs them in one): see ``_is_judged_like_pytest``.

Everything else stays on today's path and emits ``{"held_input": ""}``: not
a fix-led turn, no test file or two candidates, a file that was not read in
full, tests that all pass, a file that does not load or needs a fixture the
gate does not provide, a run that timed out or crashed. A round input that
already carries the marker is left to the router. The node never refuses and
never raises: any failure here is the empty answer.

Emits JSON: {held_input}
"""

# /// llm-orc
# files = [
#   "_helpers.py",
#   "accept_executor.py",
#   "accept_executor_runner.py",
# ]
# ///

from __future__ import annotations

import ast
import json
import posixpath
import sys

from _helpers import _FILE_HEADER_RE, accepted_test_places
from _helpers import EXISTING_TESTS_NOTE as _EXISTING_NOTE
from _helpers import FILE_RE as _FILE_RE
from _helpers import FIX_VERB_RE as _FIX_VERB_RE
from _helpers import HELD_TESTS_MARKER as _HELD_MARKER
from _helpers import TESTS_PRIMARY_RE as _TESTS_PRIMARY_RE
from _helpers import column_lines as _column_lines
from _helpers import dotted_module_name as _dotted_module_name
from _helpers import embed_block as _embed_block
from _helpers import embed_lines as _embed_lines
from _helpers import fold_workspace as _fold_workspace
from _helpers import glob_listing as _glob_listing
from _helpers import glob_listing_root as _glob_listing_root
from _helpers import held_split as _held_split
from _helpers import payload as _payload
from _helpers import raw_workspace_entries as _raw_workspace_entries
from _helpers import resolve_workspace_entries as _resolve_workspace_entries
from _helpers import split_request as _split_request
from accept_executor import _run_sandboxed
from accept_executor_runner import _FIXTURES as _RUNNER_FIXTURES

# what the executor's report says when the run itself, not a test, went wrong
_NOT_A_TEST_FAILURE = (
    "failed to load",
    "timeout after",
    "budget exhausted",
    "runner crashed",
    "unreadable runner output",
    "capped at",
)
_REPORT_LIMIT = 600
# Names pytest gives a meaning to at module level, which the gate's runner
# does not act on.
_HOOK_NAMES = frozenset(
    {
        "setup",
        "teardown",
        "setup_module",
        "teardown_module",
        "setup_function",
        "teardown_function",
        "setup_method",
        "teardown_method",
        "setup_class",
        "teardown_class",
        "setUpModule",
        "tearDownModule",
    }
)
_RESERVED_ASSIGNMENTS = frozenset(
    {"pytestmark", "__test__", "collect_ignore", "collect_ignore_glob"}
)
# pytest attributes whose behavior the gate and pytest agree on
_PYTEST_OK = frozenset({"raises", "approx", "warns"})
# names that reach outside the test's own body or make it order dependent
_BANNED_NAMES = frozenset(
    {
        "request",
        "__file__",
        "__name__",
        "globals",
        "locals",
        "vars",
        "setattr",
        "__builtins__",
    }
)
# the fixtures the gate's runner provides, from its own table
_GATE_FIXTURES = frozenset(_RUNNER_FIXTURES)


def _round_input(payload: dict[str, object]) -> str:
    for key in ("input_data", "input"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _stale_paths(context: str) -> set[str]:
    """Paths whose latest rendering was a truncated, failed or oversize read:
    a full view of them earlier in the context is not what the client last
    returned."""
    stale: set[str] = set()
    for line in _column_lines(context):
        header = _FILE_HEADER_RE.match(line)
        if header and header.group(2):
            path = header.group(1)
            while path.startswith("./"):
                path = path[2:]
            stale.add(path)
    return stale


def _target_and_tests(
    context: str, target_path: str
) -> tuple[dict[str, str], str, str] | None:
    """(workspace, target path, test path) as the context shows them, or
    None when the target or its one test file cannot be told without
    guessing."""
    base = target_path.rsplit("/", 1)[-1]
    if not base.endswith(".py") or base.startswith("test_"):
        return None
    stem = base[: -len(".py")]
    if not stem.isidentifier():
        return None
    raw = _raw_workspace_entries(context)
    entries, _rule = _resolve_workspace_entries(context, target_path)
    stale = _stale_paths(context)
    targets: list[str] = []
    tests: list[str] = []
    for (raw_path, _body), (path, _relative_body) in zip(raw, entries, strict=True):
        name = path.rsplit("/", 1)[-1]
        if name == f"test_{stem}.py" and raw_path not in stale:
            tests.append(path)
        if path == target_path or ("/" not in target_path and name == base):
            targets.append(path)
    if len(set(targets)) != 1:
        return None
    places = accepted_test_places(targets[0])
    tests = [path for path in tests if path in places]
    if len(set(tests)) != 1:
        return None
    return _fold_workspace(entries), targets[0], tests[0]


def _is_immutable_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is not Ellipsis
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and isinstance(
            node.operand.value, (int, float)
        )
    if isinstance(node, ast.Tuple):
        return all(_is_immutable_literal(item) for item in node.elts)
    return False


def _import_is_plain(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        return all(
            alias.name.split(".")[0] not in ("conftest", "_pytest")
            and (alias.name == "pytest" or not alias.name.startswith("pytest."))
            for alias in node.names
        )
    if isinstance(node, ast.ImportFrom):
        module = (node.module or "").split(".")[0]
        return (
            node.level == 0
            and module not in ("conftest", "pytest", "_pytest")
            and all(alias.name != "*" for alias in node.names)
        )
    return True


def _pytest_uses_are_plain(func: ast.FunctionDef) -> set[int]:
    """ids of the ``pytest`` names used for an attribute the gate and pytest
    agree on; an attribute outside that list is returned as ``{-1}``."""
    allowed: set[int] = set()
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "pytest"
        ):
            if node.attr not in _PYTEST_OK:
                return {-1}
            allowed.add(id(node.value))
    return allowed


def _node_is_plain(node: ast.AST, allowed_pytest: set[int]) -> bool:
    if isinstance(node, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom)):
        return False
    if isinstance(node, ast.Name):
        if node.id in _BANNED_NAMES:
            return False
        return node.id != "pytest" or id(node) in allowed_pytest
    if isinstance(node, ast.arg):
        return node.arg not in _BANNED_NAMES
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return _import_is_plain(node)
    return True


def _body_is_plain(func: ast.FunctionDef) -> bool:
    """Rule 3: nothing in the body reaches a pytest feature the runner does
    not act on, or state outside the test."""
    allowed = _pytest_uses_are_plain(func)
    if -1 in allowed:
        return False
    return all(_node_is_plain(node, allowed) for node in ast.walk(func))


def _test_signature_is_plain(func: ast.FunctionDef) -> bool:
    """Rule 2: no parameters but the fixtures the runner provides, and none
    with defaults, ``*args``, ``**kwargs`` or keyword-only."""
    args = func.args
    names = [a.arg for a in args.args]
    return (
        len(set(names)) == len(names)
        and not args.posonlyargs
        and not args.kwonlyargs
        and args.vararg is None
        and args.kwarg is None
        and not args.defaults
        and all(a.arg in _GATE_FIXTURES for a in args.args)
    )


def _is_judged_like_pytest(tests: str) -> bool:
    """Whether the gate's runner judges this test file as pytest would, apart
    from state shared between tests.

    This is the definition of what the gate judges. The runner is not pytest,
    so a file is held as the spec only when ALL of these hold; any other shape
    is "not judged by this gate" and takes today's path. No rule on the
    file's shape can say what a test body does to state another test reads
    (the target module, a helper's default, the environment, the working
    directory): such a file can pass the gate and fail under pytest, and the
    client's pytest run after the write reports it.

    1. Every top-level statement is a module docstring, an import (no star
       or relative import, no ``conftest``, nothing imported from
       pytest except by ``import pytest``), a plain ``def`` (no decorator,
       not async) named ``test_*`` or a helper whose name does not start with
       ``test`` and is not a pytest hook (helper defaults are immutable
       literals), or an assignment of an immutable literal (number, string,
       bytes, None, bool, tuple of those) to a plain name that does not start
       with ``test`` and has no meaning to pytest (``pytest_plugins``,
       ``collect_ignore``, hook names), assigned once. No classes, no ``if``/``for``/
       ``while``/``try``/``with``, no calls, no mutable module state.
    2. Every ``test_*`` takes no parameters but the runner's fixtures, has no
       defaults, ``*args`` or ``**kwargs``, is not a generator, and is not
       defined twice.
    3. No body uses ``pytest.fixture``, ``mark``, ``skip``, ``xfail``,
       ``importorskip``, ``param`` or any pytest name beyond ``raises``,
       ``approx`` and ``warns``; nor ``request``, ``global``/``nonlocal``,
       ``__file__``, ``__name__``, ``globals()``, ``locals()``, ``vars()`` or
       ``setattr``.

    A conftest.py on the way to the file is rule 4, checked by the caller,
    which knows the files in view.
    """
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return False
    seen: set[str] = set()
    return all(
        _statement_is_plain(node, seen, first=index == 0)
        for index, node in enumerate(tree.body)
    )


def _imports_target(tests: str, target: str) -> bool:
    """Whether the test file is about ``target``: a top-level
    ``import <dotted target>`` (``as`` or not), ``from <dotted target>
    import ...`` or ``from <parent package> import <target module name>``,
    with ``a/x.py`` as ``a.x`` and a root ``x.py`` as ``x``. A different
    module with the same last segment (``from b.x import f``, ``import x``
    for ``a/x.py``) is another project's file and does not count."""
    dotted = _dotted_module_name(target)
    if not dotted:
        return False
    parent, _, last = dotted.rpartition(".")
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, ast.Import) and any(a.name == dotted for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level:
            if node.module == dotted:
                return True
            if parent and node.module == parent:
                if any(a.name == last for a in node.names):
                    return True
    return False


def _defaults_are_literals(func: ast.FunctionDef) -> bool:
    """A helper's defaults are immutable literals (a mutable default is state
    shared between calls, and so between tests under pytest)."""
    defaults = [*func.args.defaults, *func.args.kw_defaults]
    return all(d is None or _is_immutable_literal(d) for d in defaults)


def _function_is_plain(node: ast.FunctionDef, seen: set[str]) -> bool:
    name = node.name
    if node.decorator_list or name in seen or name in _HOOK_NAMES:
        return False
    if name.startswith("pytest_"):
        return False
    seen.add(name)
    if name.startswith("test_") and not _test_signature_is_plain(node):
        return False
    if name.startswith("test") and not name.startswith("test_"):
        return False
    return _defaults_are_literals(node) and _body_is_plain(node)


def _assignment_is_plain(node: ast.Assign, seen: set[str]) -> bool:
    target = node.targets[0] if len(node.targets) == 1 else None
    if (
        not isinstance(target, ast.Name)
        or target.id.startswith("test")
        or target.id in _RESERVED_ASSIGNMENTS
        or target.id in _HOOK_NAMES
        or target.id.startswith("pytest_")
        or target.id in seen
        or not _is_immutable_literal(node.value)
    ):
        return False
    seen.add(target.id)
    return True


def _statement_is_plain(node: ast.stmt, seen: set[str], *, first: bool) -> bool:
    if (
        first
        and isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ):
        return True
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return _import_is_plain(node)
    if isinstance(node, ast.FunctionDef):
        return _function_is_plain(node, seen)
    if isinstance(node, ast.Assign):
        return _assignment_is_plain(node, seen)
    return False


def _conftest_seen(context: str, workspace: dict[str, str], test_path: str) -> bool:
    """Rule 4: a ``conftest.py`` in view, or in the glob listing, in a
    directory on the way from the workspace root to the test file. An absolute
    listing path that cannot be made relative counts as seen, and so does a
    truncated listing (it may have left the conftest out). A conftest the
    client never showed cannot be ruled out; most fix turns carry no listing,
    so requiring one would switch the slice off."""
    test_dir = test_path.rpartition("/")[0]
    candidates = list(workspace)
    listing = _glob_listing(context)
    if listing is not None:
        if listing.truncated:
            # a cut-off listing may have left the conftest out
            return True
        root = _glob_listing_root(context)
        for path in listing.paths:
            if path.startswith("/"):
                if not root or not path.startswith(root + "/"):
                    if path.rsplit("/", 1)[-1] == "conftest.py":
                        return True
                    continue
                path = path[len(root) + 1 :]
            candidates.append(posixpath.normpath(path))
    for path in candidates:
        directory, _, name = path.rpartition("/")
        if name != "conftest.py":
            continue
        if (
            not directory
            or test_dir == directory
            or test_dir.startswith(directory + "/")
        ):
            return True
    return False


def _red_report(workspace: dict[str, str], test_path: str) -> str:
    """The executor's report when the test file loads, needs only the
    fixtures the gate provides, and has a test that fails; else ""."""
    tests = workspace[test_path]
    if "```" in tests:
        return ""
    unprovided: list[str] = []
    passed, report, count, _control = _run_sandboxed(
        "", tests, workspace, "", "", unprovided
    )
    if passed or count == 0 or unprovided:
        return ""
    if any(phrase in report for phrase in _NOT_A_TEST_FAILURE):
        return ""
    return report[:_REPORT_LIMIT]


def held_input(round_input: str) -> str:
    """The held-round input for this round, or "" for today's path."""
    request = _split_request(round_input)
    if _held_split(round_input) is not None or not request.marked:
        return ""
    context, requirement = request.context, request.requirement
    if not _FIX_VERB_RE.match(requirement) or _TESTS_PRIMARY_RE.search(requirement):
        return ""
    named = _FILE_RE.search(requirement)
    if named is None:
        return ""
    found = _target_and_tests(context, named.group(1))
    if found is None:
        return ""
    workspace, target, test_path = found
    if not _is_judged_like_pytest(workspace[test_path]):
        return ""
    if not _imports_target(workspace[test_path], target):
        return ""
    if _conftest_seen(context, workspace, test_path):
        return ""
    report = _red_report(workspace, test_path)
    if not report:
        return ""
    return (
        f"{round_input}\n\n"
        f"{_EXISTING_NOTE}{_embed_lines(report)}."
        f" The tests below are the spec; write code that passes them.]\n\n"
        f"{_HELD_MARKER}\n```python\n{_embed_block(workspace[test_path])}\n```"
    )


def main() -> None:
    answer = ""
    try:
        answer = held_input(_round_input(_payload(sys.stdin.read().strip())))
    except Exception:  # noqa: BLE001 - this node must never fail the round
        answer = ""
    print(json.dumps({"held_input": answer}))


if __name__ == "__main__":
    main()
