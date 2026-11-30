#!/usr/bin/env python3
"""build-gated companion node: the accepted tests become a tests file (#123).

On a build-then-tests ask ("In todo/storage.py add remove(). Add tests for it
in tests/test_storage.py.") the round's own tests, the bytes the executor ran
against the candidate, ship as a second file at the destination the ask
names. This node makes them fit that file:

- it makes them standalone. Every name a test loads must be bound by the
  tests' own imports and definitions or by builtins. A name the shared
  namespace supplied only because the candidate defines it at top level gets
  one ``from <module of the target> import <names>`` line; any other unbound
  name refuses.
- a new file is the standalone tests. An existing file (its untruncated read
  is in the workspace) keeps its bytes: imports it lacks go after its header,
  the new top-level definitions are appended unchanged, and a name that
  already exists refuses. A file the workspace does not hold must be shown
  absent by a complete listing, or the turn refuses, because a client
  overwrites a file it never read without complaint.

What ships is what ran. The standalone tests file (the new tests with their
import line, before any merge) is run on its own in the gate's sandbox, in a
fresh namespace that holds none of the candidate's names, against the
candidate materialized at its real path; it ships only if it loads and every
test passes. The merged file is not executed: the existing tests may need
pytest fixtures the sandbox lacks. Its safety is that the standalone file
passed alone, the merge only adds (existing bytes kept), the result parses
and no name is rebound; real pytest in the workspace is the next slice.

Emits JSON: {companion, tests_file, content, refused}. ``refused`` carries the
reason, path-free and bounded; ``content`` is empty when ``refused`` is set,
when the round was not accepted, or when the ask is not a companion turn.
"""

# /// llm-orc
# files = [
#   "_helpers.py",
#   "accept_executor.py",
#   "accept_executor_runner.py",
#   "whole_file_run.py",
# ]
# ///

from __future__ import annotations

import ast
import builtins
import json
import keyword
import re
import sys

from _helpers import deps as _deps
from _helpers import dotted_module_name as _dotted_module_name
from _helpers import glob_listing as _glob_listing
from _helpers import payload as _payload
from _helpers import response as _response
from _helpers import split_request as _split_request
from _helpers import tests_companion_file as _tests_companion_file
from accept_executor import _run_sandboxed
from whole_file_run import FAILED as _WHOLE_FILE_FAILED
from whole_file_run import NOT_RUN_REFUSAL as _WHOLE_FILE_NOT_RUN
from whole_file_run import PASSED as _WHOLE_FILE_PASSED
from whole_file_run import SKIPPED as _WHOLE_FILE_SKIPPED
from whole_file_run import REFUSAL as _WHOLE_FILE_REFUSAL
from whole_file_run import run_whole_file_kind as _run_whole_file_kind

_BUILTINS = frozenset(dir(builtins))
_MODULE_DUNDERS = frozenset(
    {"__file__", "__name__", "__doc__", "__package__", "__spec__"}
)
_CODING_RE = re.compile(r"^#!|^[ \t\f]*#.*?coding[:=]")
_REASON_CAP = 300


class _RefusalError(Exception):
    """A reason the companion tests cannot ship."""


def _json(dep: object) -> dict[str, object]:
    try:
        parsed = json.loads(_response(dep))
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse(text: str, label: str) -> ast.Module:
    try:
        return ast.parse(text)
    except SyntaxError as error:
        raise _RefusalError(f"{label} does not parse as Python") from error


def _pattern_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
            names.add(sub.name)
        if isinstance(sub, ast.MatchMapping) and sub.rest:
            names.add(sub.rest)
    return names


def _bound_names(tree: ast.Module) -> set[str]:
    """Every name the source binds anywhere (same flat view the executor's
    own injector takes): stores, defs, parameters, handler aliases, imports,
    match captures."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            bound |= {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            bound |= {a.arg for a in (args.vararg, args.kwarg) if a}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {_alias_binding(node, a) for a in node.names}
        bound |= _pattern_names(node) if isinstance(node, ast.match_case) else set()
    return bound


def _alias_binding(node: ast.Import | ast.ImportFrom, alias: ast.alias) -> str:
    if alias.asname:
        return alias.asname
    return alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name


def _store_names(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _compound_names(node: ast.stmt) -> set[str]:
    """Names bound by a compound statement at module scope: its own targets
    and everything its blocks bind."""
    names: set[str] = set()
    if isinstance(node, (ast.For, ast.AsyncFor)):
        names |= _store_names(node.target)
        names |= _scope_names(node.body) | _scope_names(node.orelse)
    elif isinstance(node, (ast.If, ast.While)):
        names |= _scope_names(node.body) | _scope_names(node.orelse)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            if item.optional_vars is not None:
                names |= _store_names(item.optional_vars)
        names |= _scope_names(node.body)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        names |= _scope_names(node.body) | _scope_names(node.orelse)
        names |= _scope_names(node.finalbody)
        for handler in node.handlers:
            names |= _scope_names(handler.body)
            names |= {handler.name} if handler.name else set()
    elif isinstance(node, ast.Match):
        for case in node.cases:
            names |= _pattern_names(case.pattern) | _scope_names(case.body)
    return names


def _scope_names(body: list[ast.stmt]) -> set[str]:
    """Names bound at MODULE SCOPE: defs, classes, assignments and imports,
    including those inside ``if``/``for``/``while``/``try``/``with``/``match``
    blocks, but not inside function or class bodies."""
    names: set[str] = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {_alias_binding(node, a) for a in node.names}
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names |= _store_names(target)
        else:
            names |= _compound_names(node)
    return names


def _walrus_names(node: ast.AST) -> set[str]:
    """Names a ``:=`` binds at module scope inside ``node`` (function and
    class bodies have their own scope and are not entered)."""
    names: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(
            child,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
        ):
            continue
        if isinstance(child, ast.NamedExpr):
            names |= _store_names(child.target)
        names |= _walrus_names(child)
    return names


def _global_assigned(tree: ast.Module) -> set[str]:
    """Names a function declares ``global`` and assigns: bound at module
    scope once it runs, so an appended definition would be rebound."""
    names: set[str] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            declared = {
                name
                for sub in ast.walk(fn)
                if isinstance(sub, ast.Global)
                for name in sub.names
            }
            names |= declared & _store_names(fn)
    return names


def _top_level_names(tree: ast.Module) -> set[str]:
    return _scope_names(tree.body) | _walrus_names(tree) | _global_assigned(tree)


def _candidate_defined(code: str) -> set[str]:
    """What the shared namespace could only have got from the candidate's
    own definitions (imports it makes are not importable from it)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported |= {_alias_binding(node, a) for a in node.names}
    return _top_level_names(tree) - imported


def _docstring_end(tree: ast.Module) -> int:
    """Line count through the module docstring, 0 when there is none."""
    first = tree.body[0] if tree.body else None
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return first.end_lineno or 0
    return 0


def _prelude_end(tree: ast.Module, lines: list[str]) -> tuple[int, int]:
    """(line count through the shebang or encoding comment, the docstring and
    any ``from __future__`` imports, number of body statements that covers).
    Nothing may be inserted above this line."""
    end = 0
    while end < min(2, len(lines)) and _CODING_RE.match(lines[end]):
        end += 1
    used = 1 if _docstring_end(tree) else 0
    end = max(end, _docstring_end(tree))
    for node in tree.body[used:]:
        if not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            break
        used += 1
        end = max(end, node.end_lineno or end)
    return end, used


def _header(tree: ast.Module, lines: list[str]) -> tuple[int, list[ast.stmt], int]:
    """(line count through the prelude and the leading imports, those
    imports, body statements covered): where a file's header ends."""
    end, used = _prelude_end(tree, lines)
    imports: list[ast.stmt] = []
    for node in tree.body[used:]:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            break
        imports.append(node)
        used += 1
        end = node.end_lineno or end
    return end, imports, used


def _module_of(target_path: str) -> str:
    """The dotted module a ``.py`` target imports as, or refuse."""
    module = _dotted_module_name(target_path)
    parts = module.split(".") if module else []
    if (
        not target_path.endswith(".py")
        or not parts
        or not all(p.isidentifier() and not keyword.iskeyword(p) for p in parts)
    ):
        raise _RefusalError("the code's module cannot be imported by the tests")
    return module


def _make_standalone(tests: str, code: str, target_path: str) -> str:
    """The echoed tests with one import line for the names the candidate
    supplied; refuses on any other unbound name. The line sits below the
    shebang, the docstring and any ``__future__`` imports."""
    tree = _parse(tests, "the accepted tests")
    loaded = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    free = loaded - _bound_names(tree)
    supplied = sorted(free & _candidate_defined(code))
    stray = sorted(free - set(supplied) - _BUILTINS - _MODULE_DUNDERS)
    if stray:
        raise _RefusalError(
            "the accepted tests use "
            + ", ".join(stray[:5])
            + ", which nothing in them binds, so they cannot stand alone"
        )
    if not supplied:
        return tests if tests.endswith("\n") else tests + "\n"
    line = f"from {_module_of(target_path)} import {', '.join(supplied)}"
    lines = tests.splitlines()
    at, _ = _prelude_end(tree, lines)
    return "\n".join([*lines[:at], line, *lines[at:]]) + "\n"


def _verify_alone(
    standalone: str, code: str, target_path: str, workspace: dict[str, str]
) -> None:
    """Run the standalone file on its own (#123): the gate's sandbox, the
    candidate materialized at its real path, the file exec'd in a namespace
    that holds none of the candidate's names, every ``test_*`` called as the
    gate calls them. The shared-namespace run that accepted the round
    proves nothing about this file."""
    _parse(standalone, "the tests file")
    placed = {**workspace, target_path: code}
    passed, report, _count, _control = _run_sandboxed("", standalone, placed, "", "")
    if not passed:
        raise _RefusalError(f"the tests do not pass on their own: {report}"[:240])
    # each test passed in its own process; the file must also pass whole
    kind, whole_report = _run_whole_file_kind(standalone, placed)
    if kind not in (_WHOLE_FILE_PASSED, _WHOLE_FILE_SKIPPED):
        sentence = (
            _WHOLE_FILE_REFUSAL if kind == _WHOLE_FILE_FAILED else _WHOLE_FILE_NOT_RUN
        )
        raise _RefusalError(f"{sentence}: {whole_report}"[:240])


def _import_key(
    node: ast.Import | ast.ImportFrom, alias: ast.alias
) -> tuple[object, ...]:
    module = node.module if isinstance(node, ast.ImportFrom) else None
    level = node.level if isinstance(node, ast.ImportFrom) else 0
    return (type(node).__name__, level, module, alias.name, alias.asname)


def _same_plain_import(
    node: ast.Import | ast.ImportFrom, alias: ast.alias, old_tree: ast.Module
) -> bool:
    """``import os.path`` binds ``os`` exactly as ``import os`` does, so the
    file already holding either one is not rebound by the other."""
    if not isinstance(node, ast.Import) or alias.asname:
        return False
    top = alias.name.split(".")[0]
    return any(
        isinstance(old, ast.Import)
        and any(a.name.split(".")[0] == top and not a.asname for a in old.names)
        for old in old_tree.body
    )


def _imports_to_add(
    old_tree: ast.Module,
    new_imports: list[ast.stmt],
    new_lines: list[str],
    label: str,
) -> list[str]:
    """The new tests' leading imports the existing file does not have, as
    source lines. An import that would rebind a name the file already binds
    differently refuses."""
    present = {
        _import_key(node, alias)
        for node in old_tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    old_names = _top_level_names(old_tree)
    added: list[str] = []
    for node in new_imports:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        missing = [a for a in node.names if _import_key(node, a) not in present]
        if not missing:
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            raise _RefusalError(f"{label} lacks a __future__ import the tests need")
        for alias in missing:
            name = _alias_binding(node, alias)
            if name in old_names and not _same_plain_import(node, alias, old_tree):
                raise _RefusalError(f"{name} is already bound differently in {label}")
        present |= {_import_key(node, a) for a in missing}
        if len(missing) == len(node.names):
            added.append("\n".join(new_lines[node.lineno - 1 : node.end_lineno]))
        else:
            node.names = missing
            added.append(ast.unparse(node))
    return added


def _future_names(body: list[ast.stmt]) -> set[str]:
    return {
        alias.name
        for node in body
        if isinstance(node, ast.ImportFrom) and node.module == "__future__"
        for alias in node.names
    }


def _with_endings(text: str) -> list[str]:
    """``text`` split into lines that keep their own ending, so a file of
    mixed endings is written back as it was."""
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    return [*lines, parts[-1]] if parts[-1] else lines


def _merge(existing: str, tests: str, label: str) -> str:
    """The existing test file plus the new tests: imports it lacks go after
    its header, the new top-level definitions are appended unchanged, and a
    name the file already binds refuses. The existing bytes are kept as they
    are, each line with its own ending; added lines use the ending most
    lines have. New tests land at the end, so after an existing
    ``if __name__ == "__main__":`` block, which pytest still collects."""
    if re.search(r"\r(?!\n)", existing):
        raise _RefusalError(f"{label} uses old-style line endings; not merged")
    old_tree = _parse(existing, label)
    new_tree = _parse(tests, "the accepted tests")
    kept = _with_endings(existing.rstrip("\r\n"))
    old_lines = [line.rstrip("\r\n") for line in kept]
    new_lines = tests.splitlines()
    new_end, new_imports, used = _header(new_tree, new_lines)
    rest = new_tree.body[used:]
    if not rest:
        raise _RefusalError("the accepted tests define nothing to add")
    clash = sorted(
        _top_level_names(ast.Module(body=rest, type_ignores=[]))
        & _top_level_names(old_tree)
    )
    if clash:
        raise _RefusalError(f"{label} already defines {', '.join(clash[:5])}")
    futures = _future_names(new_tree.body[:used]) - _future_names(old_tree.body)
    if futures:
        raise _RefusalError(f"{label} lacks the __future__ import the tests need")
    added = _imports_to_add(old_tree, new_imports, new_lines, label)
    at, _, _ = _header(old_tree, old_lines)
    eol = "\r\n" if existing.count("\r\n") * 2 > existing.count("\n") else "\n"
    block = eol.join(new_lines[new_end:]).strip("\r\n")
    adding = [a.replace("\n", eol) + eol for a in added]
    before = "".join(kept[:at])
    if adding and before and not before.endswith("\n"):
        before += eol
    merged = "".join([before, *adding, *kept[at:]]).rstrip("\r\n")
    merged += eol * 3 + block + eol
    # a backstop: no input reaches this refusal today, since the existing
    # file parsed and what is added is whole import lines and whole nodes
    _parse(merged, "the merged tests file")
    return merged


def _existing_body(workspace: dict[str, str], tests_file: str) -> str | None:
    """The untruncated read of THAT test file, or ``None`` when the workspace
    holds none. Workspace paths are already relative to the workspace root, so
    the file is the entry at exactly ``tests_file``: a same-named file in
    another directory, or a longer path that merely ends with it (a vendored
    copy), is not in view."""
    return workspace.get(tests_file)


def _require_absent(context: str, tests_file: str) -> None:
    """A test file nobody read must be shown absent by a complete listing. A
    listing that names it, or only a same-named file elsewhere (which leaves
    open whether the client's paths are shallower), settles nothing."""
    listing = _glob_listing(context)
    if listing is None or listing.unusable or listing.truncated:
        raise _RefusalError(
            f"no complete workspace listing shows that {tests_file} is new, "
            "so it was not written"
        )
    basename = tests_file.rsplit("/", 1)[-1]
    if any(
        path.rsplit("/", 1)[-1].casefold() == basename.casefold()
        for path in listing.paths
    ):
        raise _RefusalError(f"{tests_file} exists but its full content was not read")


def _tests_file_content(
    tests: str,
    code: str,
    tests_file: str,
    target_path: str,
    workspace: dict[str, str],
    context: str,
) -> str:
    if not tests.strip():
        raise _RefusalError("the accepted round carried no tests to write")
    standalone = _make_standalone(tests, code, target_path)
    existing = _existing_body(workspace, tests_file)
    if existing is None:
        _require_absent(context, tests_file)
    _verify_alone(standalone, code, target_path, workspace)
    if existing is None:
        return standalone
    return _merge(existing, standalone, tests_file)


def _result(
    tests_file: str, content: str = "", refused: str = "", companion: bool = True
) -> str:
    return json.dumps(
        {
            "companion": companion,
            "tests_file": tests_file,
            "content": content,
            "refused": refused[:_REASON_CAP],
        }
    )


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    deps = _deps(payload)
    gather = _json(deps.get("gather"))
    # a retry round appends the rejection note (and the executor's report)
    # to the ask; the ask itself is what names the files
    request = _split_request(str(payload.get("input_data", "")))
    tests_file = _tests_companion_file(request.ask)
    if not tests_file:
        print(_result("", companion=False))
        return
    if _json(deps.get("accept_gate")).get("accept") is not True:
        print(_result(tests_file))
        return
    executor = _json(deps.get("executor"))
    raw_workspace = gather.get("workspace")
    workspace = (
        {str(k): str(v) for k, v in raw_workspace.items()}
        if isinstance(raw_workspace, dict)
        else {}
    )
    context = request.context
    try:
        content = _tests_file_content(
            str(executor.get("tests", "")),
            str(executor.get("code", "")),
            tests_file,
            str(gather.get("target_path", "")),
            workspace,
            context,
        )
    except _RefusalError as refusal:
        print(_result(tests_file, refused=str(refusal)))
        return
    print(_result(tests_file, content))


if __name__ == "__main__":
    main()
