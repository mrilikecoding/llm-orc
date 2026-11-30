#!/usr/bin/env python3
"""Serving accept gate — deterministic executor node (WP-D8, ADR-048 §1).

The builder-independent ground-truth half of the accept gate: runs the produced
tests against the produced code and reports a deterministic pass/fail. Execution
is sandboxed in a subprocess with a wall-clock timeout (ODP-1), so a runaway or
crashing test is reported as a failure, never a frozen serve. The verifier seats
downstream (judge, gate) receive only {requirement / acceptance criteria, produced
code, produced tests, execution result} and never builder reasoning, so the signal
is independent of the builder (ADR-048 §3, isolation via seat isolation).

Reads {requirement, code, tests} from the node payload; emits
{requirement, code, tests, tests_pass, n_tests, report} — the passthrough carries
the contract and artifact to the isolated judge seat.
"""

# /// llm-orc
# files = [
#   "_helpers.py",
#   "accept_executor_runner.py",
# ]
# ///

from __future__ import annotations

import ast
import builtins
import json
import keyword
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from _helpers import assign_target_names as _assign_target_names

RUNNER = Path(__file__).with_name("accept_executor_runner.py")
DEFAULT_TIMEOUT = 15.0

# #175 env slice: the runner child used to inherit this process's full
# environment, so produced code could read HOME, USER, an API key, or
# anything else via `os.environ` and embed the VALUE (not a path) in an
# exception message — the shape #168's wire rule cannot catch, since that
# rule only rejects strings containing a path separator. Measured, not
# guessed (control suite: tests/unit/serving/test_serving_accept_gate.py
# run against a child spawned with exactly this env): the runner is
# invoked by RUNNER's absolute path via `sys.executable`, itself already
# absolute, so PATH resolves nothing for this spawn and an empty
# environment runs the full suite (stdlib imports, tempfile, pytest.raises,
# asyncio, unicode) identically to an inherited one. No entry is present
# on the strength of "might be needed".
#
# What the child actually SEES is not empty (#175 review F1, derived by
# printing the child's own census): CPython's PEP 538 coercion re-injects
# LC_CTYPE=C.UTF-8 at startup — which also auto-enables UTF-8 Mode, the
# reason an env-less child reads non-ASCII files correctly on the C-locale
# CI runners — and macOS CoreFoundation adds __CF_USER_TEXT_ENCODING,
# whose first field is the operator's UID in hex. The census pin asserts
# the child's keys stay within exactly that platform-injected set, so any
# NEW entry trips it. Also deliberate, recorded not fixed: TMPDIR is gone,
# so tempfile falls back to /tmp rather than the per-user dir (#85's
# containment surface); and the env var is the only route scrubbed —
# expanduser/pwd/getpass still resolve the home directory and username
# (#175's vocabulary half, riding #180/#142).
_CHILD_ENV: dict[str, str] = {}

# per-test isolation (seat-quality design 2026-07-09): each test function
# runs in its own subprocess with its own fresh materialized directory, so
# module globals and written files cannot leak across tests. Bounded and
# surfaced — no silent caps.
_MAX_ISOLATED_TESTS = 20

# #171: the runtime ablation control's honest, path-free refusal reason —
# the tests passed, but they would have passed identically with the
# deliverable's bytes absent, so `accept: true` would be a claim about a
# file that never participated. Flows through accept_gate (build-gated) and
# refix_envelope (re-fix) as accept_reason unchanged; a single constant so
# neither downstream consumer can drift from the wording the other reads.
_NONPARTICIPATION_REASON = "the tests never exercise the deliverable"

# #171 review F2: a control that CANNOT run (the aggregate budget is spent
# by the time we would spawn it) must never silently default to
# "necessity not disproven" — that is indistinguishable on the wire from a
# control that genuinely ran and failed, and reports "all passed" for a
# verdict that was never reached. Distinct from _NONPARTICIPATION_REASON so
# an operator (or a test) can tell "proven unnecessary" from "never
# checked" apart.
_ABLATION_BUDGET_REASON = (
    "the runtime ablation control could not run within the aggregate budget"
)

# #84: the second control runs the round's tests against the file as it was.
# Refusal reasons for an edit, each naming the target by basename only
# (#168). The first is the verdict; the other two are the cases where the
# control could not give one, and neither is ever counted as a failing test.
_PRIOR_PASSES_REASON = (
    "the tests pass on {name} as it was before this change, "
    "so they do not test the change"
)
_CANDIDATE_UNCHANGED_REASON = (
    "the build left {name} exactly as it was, so there is no change to accept"
)
_PRIOR_UNKNOWN_REASON = (
    "{name} exists but was not read whole, so the tests cannot be checked against it"
)
_PRIOR_UNPLACED_REASON = (
    "cannot tell whether {name} is a file already in the workspace, "
    "so the tests cannot be checked against it"
)
_PRIOR_UNFINISHED_REASON = (
    "the check of the tests against {name} as it was did not finish"
)
# the detector (``_hybrid``): how many names, and how much of each, it reports
_MAX_NAMES_SHOWN = 6
_MAX_NAME_SHOWN = 40


def _stmt_scope_names(node: ast.stmt) -> set[str]:
    """The public module-scope names ONE statement binds or recurses
    into — the per-node half of ``_module_scope_names`` (split out to
    keep both functions simply-branched)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return set() if node.name.startswith("_") else {node.name}
    if isinstance(node, ast.Assign):
        names: set[str] = set()
        for target in node.targets:
            names |= _assign_target_names(target)
        return names
    if isinstance(node, ast.AnnAssign):
        return _assign_target_names(node.target) if node.value is not None else set()
    if isinstance(node, ast.If):
        return _module_scope_names(node.body) | _module_scope_names(node.orelse)
    if isinstance(node, ast.Try):
        names = _module_scope_names(node.body)
        for handler in node.handlers:
            names |= _module_scope_names(handler.body)
        names |= _module_scope_names(node.orelse)
        names |= _module_scope_names(node.finalbody)
        return names
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return _module_scope_names(node.body)
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        return _module_scope_names(node.body) | _module_scope_names(node.orelse)
    return set()


def _module_scope_names(stmts: list[ast.stmt]) -> set[str]:
    """Public names bound anywhere inside ``stmts`` while staying in
    MODULE scope (#182 slice B-1, review F2 fix).

    Recurses into control-flow bodies that do NOT introduce a new scope —
    ``if``/``else``, ``try``/``except``/``else``/``finally``, ``with``,
    ``for``/``while`` (and their ``async`` forms) — so a name moved into
    one of these (an ordinary hardening edit: ``CONFIG = {...}`` wrapped
    in a ``try/except`` to survive a bad env) still counts as defined.
    Does NOT recurse into a def/class's OWN body — that introduces local
    scope and its names are not module-level bindings."""
    names: set[str] = set()
    for node in stmts:
        names |= _stmt_scope_names(node)
    return names


def _surface_missing_names(code: str, prior_surface: list[str]) -> list[str]:
    """#182 slice B-1: names the prior module's public surface (gather's
    ``prior_surface``, #171's strict ``public_top_level_names`` applied
    to the PRIOR body only) that the deliverable no longer binds anywhere
    at module scope.

    Review F2 fix (wrong-reject): the two sides are asymmetric on
    purpose. The PRIOR's promise is read strictly (``public_top_level_names``,
    ``tree.body`` only) — that is what the surface commits to. The
    DELIVERABLE is read liberally (``_module_scope_names``, recursing
    into if/try/with/for) — an ordinary edit that moves a top-level
    assignment into a ``try/except`` for hardening still binds the name
    at runtime, and refusing that is a wrong-reject of a real edit, not a
    caught fragment.

    Review F1 (rework): this is emitted as ITS OWN field alongside the
    real sandboxed run, never instead of it — the accept gate is what
    ANDs it into the final verdict and composes the refusal sentence.

    [] when there is no prior surface to check (``prior_surface`` empty —
    greenfield, or the target's prior body was never visible in context),
    the deliverable's own names are a superset of it (a real edit, or a
    byte-identical resubmission), OR (review F5 fix) the deliverable does
    not PARSE at all: a candidate that fails to load "defines" nothing
    because it never loads, not because it dropped a name — treating a
    SyntaxError as an empty surface would claim the former and preempt
    the honest, line-numbered load failure the real sandboxed run below
    reports instead."""
    if not prior_surface:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    defined = frozenset(_module_scope_names(tree.body))
    return sorted(name for name in prior_surface if name not in defined)


# A bare-name assert on a name the tests never assign (``assert load`` /
# ``assert load, "msg"``) checks only module-object truthiness — a defined
# function is always truthy, so the line carries no test value, and the
# 4-arm tier spike (2026-07-09) showed no seat at any tier/thinking mode
# satisfies a garbage one. Stripped before execution; the echoed (shipped)
# tests are the sanitized suite. ``assert result`` on an assigned local is
# a real truthiness check and is kept.
_BARE_ASSERT_RE = re.compile(r"^\s*assert\s+([A-Za-z_]\w*)\s*(?:,.*)?$")


def _sanitize_tests(tests: str) -> tuple[str, int]:
    """Tests with value-free bare-name assert lines removed, and the count.

    "Assigned" is computed via the AST (``_bound_names``): every
    Store-context name, for/with/walrus target, parameter, def/class name,
    and import alias — not just a plain ``name = ...`` line — so a bare
    assert on any of those is a real check, not a value-free reference.
    Unparseable tests skip sanitization entirely (mirrors the injector).
    """
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return tests, 0
    assigned = _bound_names(tree)
    kept: list[str] = []
    dropped = 0
    # Skip Python keywords and built-in constants that are intentionally asserted
    skip_names = {"True", "False", "None", "__name__", "__doc__"}
    for line in tests.splitlines():
        match = _BARE_ASSERT_RE.match(line)
        if (
            match
            and match.group(1) not in assigned
            and not keyword.iskeyword(match.group(1))
            and match.group(1) not in skip_names
        ):
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept) + ("\n" if tests.endswith("\n") else ""), dropped


# The 8b test-writer omits its own imports (live probe 2026-07-09:
# os.path.exists / pytest.raises with no import lines) — a defect no code
# regeneration can fix, since the code cannot define pytest. Deterministic
# repair, same shape as gather's workspace-import injection: unbound
# whitelisted module names get their import prepended, and the echoed
# (shipped) tests carry it, making the artifact self-contained. Names
# outside the whitelist stay uninjected and reject honestly.
_INJECTABLE_MODULES = frozenset(
    {
        "collections",
        "contextlib",
        "functools",
        "itertools",
        "json",
        "math",
        "os",
        "pathlib",
        "pytest",
        "re",
        "string",
        "sys",
        "tempfile",
        "time",
        "unittest",
    }
)

_BUILTIN_NAMES = frozenset(dir(builtins))


def _param_names(args: ast.arguments) -> set[str]:
    """Every name a function's parameter list binds, including *args/**kwargs."""
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _bound_names(tree: ast.Module) -> set[str]:
    """Every name the tests source binds: assignments, for/with targets (all
    ``ast.Name`` in Store context), def/class names, function AND lambda
    parameters, except-handler aliases, and import aliases — the rest are
    candidates for import injection. Lambda params and handler aliases were
    missed pre-review (probe P3b, 2026-07-10): harmless for injection (it
    only errs toward injecting) but excision turned the gap into silently
    dropping a good test."""
    bound = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            bound |= _param_names(node.args)
        if isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {a.asname or a.name.split(".")[0] for a in node.names}
    return bound


def _inject_test_imports(tests: str, code: str) -> tuple[str, int]:
    """Tests with missing whitelisted imports prepended, and the count.

    Injection candidates exclude any name the code binds — an injected
    ``import os`` must never shadow a code-defined ``os`` in the runner's
    shared namespace, or a code bug (``os = None``) would be masked
    instead of failing its test.
    """
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return tests, 0
    try:
        code_bound = _bound_names(ast.parse(code))
    except SyntaxError:
        code_bound = set()
    loaded = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    unbound = loaded - _bound_names(tree) - _BUILTIN_NAMES - code_bound
    missing = sorted(unbound & _INJECTABLE_MODULES)
    if not missing:
        return tests, 0
    prelude = "\n".join(f"import {name}" for name in missing)
    return f"{prelude}\n\n{tests}", len(missing)


def _calls_unbound_name(func: ast.AST, bound: set[str]) -> bool:
    """Whether a test function calls a bare name outside ``bound`` — a
    guaranteed NameError no code regeneration can convert."""
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id not in bound
        for n in ast.walk(func)
    )


def _excise_unbound_callable_tests(tests: str, code: str) -> tuple[str, int]:
    """Tests minus the ones calling a name bound nowhere, and the count.

    Spike 2026-07-10 (turn6_s2/turn6_s5): ``assert file_exists(...)`` — a
    call to a bare name the tests never bind, the code deliverable never
    defines, and neither builtins nor the injectable-module whitelist can
    supply. The line NameErrors in every round; excising that one test and
    running the remainder is honest, where name-mapping (``file_exists ->
    os.path.exists``) would risk changing intent. Scope: top-level
    ``test_*`` functions (per-test isolation's unit). Bounded: if excision
    would drop ALL test units, the suite is returned unchanged so the
    round rejects on the real NameError — regardless of whether a class is
    ALSO present in the file (#176 review round 1, F5): this function has
    no way to verify at analysis time whether that class will contribute
    anything runnable (a plain helper never will), and guessing wrong
    would destroy the only evidence of the real failure with nothing to
    replace it. Declining costs nothing — a doomed test NameErrors for
    real either way, class or no class. The echoed (shipped) tests are the
    excised suite, per the v0.18.7 repair convention.
    """
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return tests, 0
    try:
        code_bound = _bound_names(ast.parse(code))
    except SyntaxError:
        code_bound = set()
    bound = _bound_names(tree) | code_bound | _BUILTIN_NAMES | _INJECTABLE_MODULES
    test_funcs = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name.startswith("test_")
    ]
    doomed = [f for f in test_funcs if _calls_unbound_name(f, bound)]
    if not doomed or len(doomed) == len(test_funcs):
        return tests, 0
    lines = tests.splitlines()
    for func in sorted(doomed, key=lambda f: f.lineno, reverse=True):
        start = min([func.lineno, *(d.lineno for d in func.decorator_list)]) - 1
        del lines[start : (func.end_lineno or func.lineno)]
    return "\n".join(lines) + ("\n" if tests.endswith("\n") else ""), len(doomed)


def _is_bare_os_removal(stmt: ast.stmt) -> bool:
    """A bare ``os.remove(...)`` / ``os.unlink(...)`` expression statement."""
    if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
        return False
    func = stmt.value.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr in ("remove", "unlink")
        and isinstance(func.value, ast.Name)
        and func.value.id == "os"
    )


def _setup_removals(
    node: ast.FunctionDef | ast.AsyncFunctionDef, code_bound: set[str]
) -> list[ast.stmt]:
    """Bare removals in the SETUP region only — before the first statement
    that references a code-bound name. A removal AFTER the code ran is an
    implicit the-file-was-created assertion; wrapping it would neuter the
    check and accept code that never writes (review probe P2b,
    2026-07-10)."""
    removals: list[ast.stmt] = []
    for stmt in node.body:
        if _is_bare_os_removal(stmt):
            removals.append(stmt)
            continue
        loads = {
            n.id
            for n in ast.walk(stmt)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        if loads & code_bound:
            break
    return removals


def _guard_unconditional_removals(tests: str, code: str) -> tuple[str, int]:
    """Tests with bare SETUP-position removals suppressed, and the count.

    Spike 2026-07-10 (turn6_s4 r1+r2): setup deletes a file that never
    exists in the fresh per-test sandbox — per-test isolation itself
    created this failure mode — and the FileNotFoundError fires before any
    assert. A bare ``os.remove(...)`` / ``os.unlink(...)`` expression
    statement in a test function's setup region (before any code-bound
    name is referenced, so never one already inside try/with and never a
    post-call existence check) is wrapped in ``with contextlib.suppress(
    FileNotFoundError):``; the contextlib import arrives via the existing
    injection mechanism. Same shape as import injection: the artifact
    becomes self-consistent without touching what it asserts about the
    code. The echoed (shipped) tests carry the wrap.
    """
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return tests, 0
    try:
        code_bound = _bound_names(ast.parse(code)) - _BUILTIN_NAMES
    except SyntaxError:
        code_bound = set()
    targets = [
        stmt
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
        for stmt in _setup_removals(node, code_bound)
    ]
    if not targets:
        return tests, 0
    lines = tests.splitlines()
    for stmt in sorted(targets, key=lambda s: s.lineno, reverse=True):
        start, end = stmt.lineno - 1, stmt.end_lineno or stmt.lineno
        indent = " " * stmt.col_offset
        block = [f"{indent}with contextlib.suppress(FileNotFoundError):"] + [
            f"    {line}" for line in lines[start:end]
        ]
        lines[start:end] = block
    return "\n".join(lines) + ("\n" if tests.endswith("\n") else ""), len(targets)


def _is_assert_false(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Assert)
        and isinstance(stmt.test, ast.Constant)
        and stmt.test.value is False
    )


def _is_vacuous_else(orelse: list[ast.stmt]) -> bool:
    """Absent, or a single constant-bool assert (``assert False, msg`` /
    ``assert True, msg``) — an else that can never check a value."""
    if not orelse:
        return True
    if len(orelse) != 1:
        return False
    stmt = orelse[0]
    return (
        isinstance(stmt, ast.Assert)
        and isinstance(stmt.test, ast.Constant)
        and isinstance(stmt.test.value, bool)
    )


def _exception_source(exc: ast.expr | None) -> tuple[str, str]:
    """(source form, declared name) for a bare or dotted exception type —
    ``ValueError`` -> ("ValueError", "ValueError"); the Attribute form
    ``json.JSONDecodeError`` (validation replays 2026-07-10: the natural
    spelling for the storage turn, rejected in every sample) ->
    ("json.JSONDecodeError", "JSONDecodeError"). ("", "") otherwise."""
    if isinstance(exc, ast.Name):
        return exc.id, exc.id
    if isinstance(exc, ast.Attribute) and isinstance(exc.value, ast.Name):
        return f"{exc.value.id}.{exc.attr}", exc.attr
    return "", ""


def _declares_expectation(msg: str, declared: str) -> bool:
    """A positive, whole-word declaration that the named exception is
    expected. Substring matching was a wrong-accept vector (review probes
    2026-07-10): "Unexpected ValueError" contains "expected" and would
    invert a correct must-not-raise guard; "Error" is a substring of
    "KeyError" and matched the wrong class. Whole-word ``expected`` never
    matches inside "unexpected"; a negation token anywhere refuses; the
    exception name must appear as a whole word."""
    lowered = msg.lower()
    if not re.search(r"\bexpected\b", lowered):
        return False
    if re.search(r"\b(?:not|never|no)\b", lowered):
        return False
    return bool(re.search(rf"\b{re.escape(declared)}\b", msg))


def _declared_expected_exception(handler: ast.excepthandler) -> str:
    """The exception source a handler both catches and declares expected —
    ``except <E>: assert False, "...expected...<E>..."`` — else ''."""
    if not isinstance(handler, ast.ExceptHandler):
        return ""
    if len(handler.body) != 1 or not _is_assert_false(handler.body[0]):
        return ""
    stmt = handler.body[0]
    msg = stmt.msg if isinstance(stmt, ast.Assert) else None
    if not (isinstance(msg, ast.Constant) and isinstance(msg.value, str)):
        return ""
    source, declared = _exception_source(handler.type)
    if source and _declares_expectation(msg.value, declared):
        return source
    return ""


def _inverted_expectation(stmt: ast.stmt) -> tuple[ast.Call, str] | None:
    """(call, exception name) when a statement matches the inverted
    exception-expectation signature exactly; ``None`` otherwise.

    The exact AST signature (spike 2026-07-10, turn6_s2 r1+r2 and
    turn1_s5 r2): a try whose body is a single bare call; EVERY handler
    body is a single ``assert False``; the first handler catches a named
    exception and its message declares that raise expected ("Expected
    TypeError"); the else is absent or a vacuous constant-bool assert.
    Such a test punishes exactly the raise its own message expects — the
    assert-False belongs after the call / in else. Anything outside the
    signature (a real else assert, an assert inside the try body, a
    message that doesn't declare the expectation) is ambiguous and stays
    untouched, so a correct must-not-raise guard is never inverted.
    """
    if not isinstance(stmt, ast.Try) or stmt.finalbody or not stmt.handlers:
        return None
    if len(stmt.body) != 1:
        return None
    call_stmt = stmt.body[0]
    if not (isinstance(call_stmt, ast.Expr) and isinstance(call_stmt.value, ast.Call)):
        return None
    if not all(len(h.body) == 1 and _is_assert_false(h.body[0]) for h in stmt.handlers):
        return None
    exc_name = _declared_expected_exception(stmt.handlers[0])
    if not exc_name or not _is_vacuous_else(stmt.orelse):
        return None
    return call_stmt.value, exc_name


def _rewrite_inverted_expectations(tests: str) -> tuple[str, int]:
    """Tests with inverted exception-expectations rewritten to the
    canonical ``with pytest.raises(<E>): <call>`` form, and the count.
    The pytest import arrives via the existing injection mechanism; the
    echoed (shipped) tests carry the rewrite (v0.18.7 convention)."""
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return tests, 0
    found: list[tuple[ast.Try, ast.Call, str]] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_"):
            continue
        for stmt in node.body:
            match = _inverted_expectation(stmt)
            if match is not None and isinstance(stmt, ast.Try):
                found.append((stmt, match[0], match[1]))
    if not found:
        return tests, 0
    lines = tests.splitlines()
    for try_stmt, call, exc_name in sorted(
        found, key=lambda item: item[0].lineno, reverse=True
    ):
        start = try_stmt.lineno - 1
        end = try_stmt.end_lineno or try_stmt.lineno
        indent = " " * try_stmt.col_offset
        call_src = ast.get_source_segment(tests, call) or ast.unparse(call)
        lines[start:end] = [
            f"{indent}with pytest.raises({exc_name}):",
            f"{indent}    {call_src}",
        ]
    return "\n".join(lines) + ("\n" if tests.endswith("\n") else ""), len(found)


def _from_dependencies(envelope: dict[str, object]) -> dict[str, object] | None:
    """The ``{requirement, code, tests}`` contract from a dependency (the
    build-gated ``gather`` node), when the executor runs inside the ensemble.
    Returns ``None`` in flat direct-payload mode (no such dependency)."""
    deps = envelope.get("dependencies")
    if not isinstance(deps, dict):
        return None
    for node in deps.values():
        response = node.get("response") if isinstance(node, dict) else None
        if not isinstance(response, str):
            continue
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "code" in parsed and "tests" in parsed:
            return parsed
    return None


def _payload(envelope: dict[str, object]) -> dict[str, object]:
    """Extract the task payload across llm-orc's envelope formats: a root node
    arrives as ``{"input": "<json>"}``, a dependent node as
    ``{"input_data": ..., "dependencies": {...}}``; else the envelope itself."""
    for key in ("input_data", "input"):
        value = envelope.get(key)
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value.strip():
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return envelope


def _timeout() -> float:
    raw = os.environ.get("LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT", "")
    try:
        return float(raw) if raw else DEFAULT_TIMEOUT
    except ValueError:
        return DEFAULT_TIMEOUT


_BUDGET_MULTIPLIER = 3.0


def _aggregate_budget() -> float:
    """Total wall budget across isolated children: per-child timeout × 3
    by default, LLM_ORC_ACCEPT_EXECUTOR_BUDGET overrides (seconds). The
    per-child timeout bounds one runaway test; this bounds the SUITE —
    per-test isolation multiplied the old single-run bound by the child
    count, and an interactive serve cannot absorb 21× (review finding,
    seat-quality arc 2026-07-09)."""
    raw = os.environ.get("LLM_ORC_ACCEPT_EXECUTOR_BUDGET", "")
    try:
        return float(raw) if raw else _timeout() * _BUDGET_MULTIPLIER
    except ValueError:
        return _timeout() * _BUDGET_MULTIPLIER


def _enumerate_tests(tests: str) -> tuple[list[str], bool] | None:
    """(top-level test_* function names, has_cases), or ``None`` when the
    tests don't parse — the caller falls back to one legacy run.

    ``has_cases`` is the presence of ANY module-level class (#176 review
    round 1): guessing TestCase-ness from base names (aliased imports,
    locally-derived bases, a local class that just happens to be named
    ``TestCase``) was demonstrated wrong in both directions — under a
    real TestCase reached through an unrecognised base (wrong ACCEPT: the
    failing test never runs) and over a helper whose base merely LOOKS
    like TestCase by name (wrong REJECT). The guess is not needed: the
    runner decides what actually executes via a real
    ``issubclass(obj, unittest.TestCase)`` check, and the caller (
    ``_run_children`` / ``_run_sandboxed``) treats an empty ``__cases__``
    dispatch as informationless rather than as a failure, so a false
    positive here costs nothing but one wasted child run.

    Completeness invariant: per-test isolation only ever runs the names
    returned here, but only ``tree.body`` is visible to the caller's child
    dispatch. A ``test_*`` def nested anywhere else (module-level if/try/
    for, or inside another def) would therefore be silently dropped from
    the run — legacy's single whole-module exec picks it up regardless of
    nesting. So if any such nested test def exists, return ``None`` and
    let the caller fall back to that legacy run instead of losing it.
    """
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return None
    top_level_defs = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name.startswith("test_")
    ]
    top_level_ids = {id(n) for n in top_level_defs}
    nested_exists = any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name.startswith("test_")
        and id(n) not in top_level_ids
        for n in ast.walk(tree)
    )
    if nested_exists:
        return None
    names = [n.name for n in top_level_defs]
    has_cases = any(isinstance(n, ast.ClassDef) for n in tree.body)
    return names, has_cases


def _safe_relative_path(path: str) -> str | None:
    """``path`` unchanged when it is a safe sandbox-relative destination;
    ``None`` (refuse — never sanitize, #184 mechanism 2) when it is
    absolute, contains a ``..`` component that would escape the sandbox
    root, or (#184 A4) is a directory-shaped or otherwise degenerate
    header this check can catch by SYNTAX alone: a NUL byte, a bare ``.``,
    a trailing separator, or any ``.``/empty path component (``todo//x.py``,
    ``todo/./x.py``). A header that collides with another at WRITE TIME
    (a bare ``todo`` alongside ``todo/storage.py`` — both individually
    look like ordinary relative paths) cannot be caught by syntax; that is
    ``_write_at``'s job, defensively."""
    if not path or path.startswith("/") or path.startswith("\\"):
        return None
    if "\x00" in path or path.endswith("/") or path == ".":
        return None
    if any(part in ("", ".", "..") for part in path.split("/")):
        return None
    return path


def _unplaceable_workspace_files(workspace: dict[str, str] | None) -> list[str]:
    """Bare basenames of workspace entries that CANNOT be placed in the
    sandbox (#184 A2) — an absolute path, or one that would escape the
    sandbox root, surviving root resolution (two absolute headers sharing
    no common project root, say). Computed once, statically, alongside the
    real run (never instead of it — the #171/#182-B-1 precedent): a turn
    whose workspace could not be fully mirrored must refuse rather than
    silently run against a partial, or empty, one. Basenames only, never
    the unplaceable path itself — the refusal this feeds must stay
    path-free (#168 discipline)."""
    if not workspace:
        return []
    names = [
        _wire_name(path) for path in workspace if _safe_relative_path(path) is None
    ]
    return sorted(names)


def _wire_name(path: str) -> str:
    """The last non-empty component of ``path`` with control characters
    removed, or ``(unnamed)`` — review C1: ``todo/`` used to reach the
    wire as ``todo/`` and a NUL byte verbatim."""
    parts = [part for part in path.split("/") if part]
    last = parts[-1] if parts else ""
    printable = "".join(ch for ch in last if ch.isprintable())
    return printable or "(unnamed)"


def _write_at(tmp: str, relative_path: str, content: str) -> None:
    """Best-effort write — #184 A4: a workspace collision ``_safe_relative
    _path`` cannot catch by syntax (a bare ``todo`` entry alongside
    ``todo/storage.py``: the SECOND write's ``mkdir(parents=True)`` lands
    on a FILE, not a directory) must never crash the whole executor with
    an uncaught traceback naming the sandbox's own tmp path. Silently
    skipped on failure, same fail-safe spirit as a path-safety refusal —
    this is a placement collision, not a value worth raising over."""
    try:
        dest = Path(tmp) / relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    except (OSError, ValueError):
        pass


def _materialize(
    tmp: str,
    code: str,
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    target_path: str = "",
) -> tuple[Path, Path]:
    """Write one child's fresh sandbox dir: conversation-written workspace
    files at their REAL relative paths (creating directories; an absolute
    or escaping path is refused, never sanitized — #184 mechanism 2), then
    the edit turn's target-file shadow at its real destination (``
    target_path`` when given, else the flat ``target_file`` — the re-fix
    route's back-compat shape), then solution.py and tests.py — the
    runner's namespace model is unchanged; only real-path materialization
    is added beside it (#184 mechanism 3: the runner's ``sys.path[0]`` is
    already the sandbox root, so a package directory placed here is
    importable, ``__init__.py`` or not).

    The runner's OWN two root-level files (``solution.py``/``tests.py``)
    are reserved by their FULL path, not basename (#184 A3) — a nested
    ``todo/tests.py`` is a real package module, unrelated to the runner's
    root-level fixture, and must not vanish just because it shares that
    one basename."""
    for name, body in (workspace or {}).items():
        safe = _safe_relative_path(name)
        if not safe or safe in ("solution.py", "tests.py"):
            continue
        _write_at(tmp, safe, str(body))
    shadow = target_path or target_file
    safe_shadow = _safe_relative_path(shadow) if shadow else None
    if safe_shadow and safe_shadow not in ("solution.py", "tests.py"):
        _write_at(tmp, safe_shadow, code)
    code_path = Path(tmp) / "solution.py"
    tests_path = Path(tmp) / "tests.py"
    code_path.write_text(code, encoding="utf-8")
    tests_path.write_text(tests, encoding="utf-8")
    return code_path, tests_path


_ChildResult = tuple[bool, str, int, list[str], list[str]]


def _run_one(
    code: str,
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    only: str | None,
    timeout: float,
    target_path: str = "",
) -> _ChildResult:
    result, _finished = _run_child(
        code, tests, workspace, target_file, only, timeout, target_path
    )
    return result


def _run_child(
    code: str,
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    only: str | None,
    timeout: float,
    target_path: str = "",
) -> tuple[_ChildResult, bool]:
    """(result, finished): ``finished`` is False when the child timed out,
    crashed, or printed output that did not parse — the result then carries
    only a path-free report. A caller that must tell a test that FAILED
    from a run that never produced a verdict reads ``finished``."""
    with tempfile.TemporaryDirectory() as tmp:
        code_path, tests_path = _materialize(
            tmp, code, tests, workspace, target_file, target_path
        )
        argv = [sys.executable, str(RUNNER), str(code_path), str(tests_path)]
        if only is not None:
            argv += ["--only", only]
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                check=False,
                env=_CHILD_ENV,
            )
        except subprocess.TimeoutExpired:
            return (False, f"timeout after {timeout:g}s", 0, [], []), False
    if completed.returncode != 0:
        # #168 review round 1: the child's stderr is a TRACEBACK naming the
        # runner's absolute path, and refix_envelope binds this report
        # straight to accept_reason, which emit ships to the client. The
        # exit code is the actionable part and cannot carry a path.
        return (
            (False, f"runner crashed (exit {completed.returncode})", 0, [], []),
            False,
        )
    try:
        verdict = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return (False, "unreadable runner output", 0, [], []), False
    leaked = verdict.get("leaked_classes", [])
    unprovided = verdict.get("fixtures_unprovided", [])
    return (
        (
            bool(verdict.get("tests_pass", False)),
            str(verdict.get("report", "")),
            int(verdict.get("n_tests", 0)),
            [str(name) for name in leaked] if isinstance(leaked, list) else [],
            # parameter identifiers only: anything else is dropped, not shipped
            [n for n in unprovided if isinstance(n, str) and n.isidentifier()]
            if isinstance(unprovided, list)
            else [],
        ),
        True,
    )


def _ablation_reason(
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    timeout: float,
    deadline: float,
    target_path: str = "",
) -> str:
    """The #171 participation reason for a control run starting now: ""
    (participates — the control failed or crashed, proving necessity),
    ``_NONPARTICIPATION_REASON`` (the control also passed), or
    ``_ABLATION_BUDGET_REASON`` (F2: ``deadline`` has already passed, so
    the control does not run at all — FAIL CLOSED with an honest, distinct
    reason rather than silently defaulting to "necessity not disproven").

    ``target_file``/``target_path`` are threaded straight into the
    control's own materialization WITH the empty ``code`` (F3): the
    deliverable's bytes must be absent from EVERY destination they were
    written to, including the target-file shadow — and (#184 mechanism 2)
    that shadow is the deliverable's REAL destination, nested directory
    included, not a flat basename copy that would leave a nested stale
    file un-emptied. Skipping the shadow instead (reverting the
    destination to the workspace's own stale copy) answers "was this
    necessary GIVEN WHAT THE CLIENT ALREADY HAS", not "were these bytes
    necessary" — measured live turns are additive edits whose suite covers
    only the unchanged half, and reverting to the stale copy wrongly
    refused both.
    """
    if time.monotonic() >= deadline:
        return _ABLATION_BUDGET_REASON
    control_ok, _report, _n_tests, _leaked, _unprov = _run_one(
        "", tests, workspace, target_file, None, timeout, target_path
    )
    return _NONPARTICIPATION_REASON if control_ok else ""


def _scope_stmts(stmts: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Every statement that runs at module scope: ``stmts`` and the bodies of
    the control flow in them, but not the bodies of defs and classes."""
    for node in stmts:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if isinstance(block, list):
                yield from _scope_stmts(block)
        for handler in getattr(node, "handlers", []):
            yield from _scope_stmts(handler.body)


def _target_names(target: ast.expr) -> set[str]:
    """Every plain name an assignment target binds, private ones too."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for elt in target.elts for name in _target_names(elt)}
    return set()


def _binds(node: ast.stmt) -> set[str]:
    """The names one statement binds at module scope: a def, a class, an
    assignment target or an import alias, private names included."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {n for target in node.targets for n in _target_names(target)}
    if isinstance(node, ast.AnnAssign) and node.value is not None:
        return _target_names(node.target)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {a.asname or a.name.split(".")[0] for a in node.names if a.name != "*"}
    return set()


def _source_of(code: str, node: ast.stmt) -> str:
    """The statement's own source, decorators included."""
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        end = node.end_lineno or node.lineno
        return "\n".join(code.splitlines()[decorators[0].lineno - 1 : end])
    return ast.get_source_segment(code, node) or ""


def _hybrid(code: str, prior: str, ask: str) -> tuple[str, list[str]]:
    """(source, names) of the third control, or ("", []) when it does not run.

    The source is the prior file's bytes, a blank line, then the candidate's
    ADDITIONS in candidate order: every top-level import (``__future__``
    aside), and every top-level def, class or assignment that binds only
    names the prior does not bind at module scope and the ask does not
    mention as a whole word. Private names count. A statement that binds a
    mix of old and new names, or a name the ask uses, is not an addition,
    and neither is anything inside a module-level ``if`` or ``try``.
    Nothing of the prior is edited.

    ``names`` are what the executor reports: the names the additions bind, else
    the names the added imports bind. The control runs only when there are
    some; a candidate without them returns ("", []) and is judged as before.
    A prior or candidate that does not parse is judged as before too."""
    try:
        tree, before = ast.parse(code), ast.parse(prior)
    except SyntaxError:
        return "", []
    old: set[str] = set()
    for node in _scope_stmts(before.body):
        old |= _binds(node)
    parts: list[str] = []
    new_names: set[str] = set()
    imported: set[str] = set()
    for node in tree.body:
        bound = _binds(node)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if getattr(node, "module", None) != "__future__":
                parts.append(_source_of(code, node))
                imported |= bound - old
        elif bound and not bound & old and not any(_named(n, ask) for n in bound):
            parts.append(_source_of(code, node))
            new_names |= bound
    shown = sorted(new_names or imported)
    if not shown:
        return "", []
    gap = "" if prior.endswith("\n") else "\n"
    source = prior + gap + "\n" + "\n".join(parts) + "\n"
    return source, [n[:_MAX_NAME_SHOWN] for n in shown[:_MAX_NAMES_SHOWN]]


def _named(name: str, ask: str) -> bool:
    """Whether the ask uses ``name`` as a whole word."""
    return re.search(rf"\b{re.escape(name)}\b", ask) is not None


def _prior_reason(
    code: str,
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    timeout: float,
    deadline: float,
    target_path: str,
    prior_status: str,
    children: list[str | None] | None = None,
    ask: str = "",
    additions: list[str] | None = None,
) -> str:
    """The #84 refusal reason for an edit whose tests pass on the file as it
    was, or "" (participates). Only an edit with a known or unknown before
    is checked; a new file, a round with no ``prior_status`` (re-fix,
    tests-only) and an existing-tests round never reach here.

    ``unknown`` and ``unplaced`` refuse without running anything, each on
    its own reason: the file exists and was not read whole, or whether it
    is a file already in the workspace cannot be told. ``known`` runs the same
    repaired tests again with "the file as it was" at BOTH destinations
    (the target's shadow and ``solution.py``), the way the real run ran
    them: one isolated child per test (``children``), or one process when
    the real run was one. "The file as it was" is the workspace's bytes
    for the target, unchanged. Some test failing there participates; every
    test passing refuses. A control starts only before ``deadline`` (F2,
    fail closed); a budget that runs out before any test failed refuses on
    the budget reason, and a child that did not finish (timeout, runner
    crash, unreadable output) is inconclusive and refuses on its own
    reason, never counted as a failing test. A prior that does not parse
    or load fails every test that imports it, so an edit that fixes it
    participates.

    A participating round may then run the detector (``_hybrid``), which
    never changes this answer: it fills ``additions`` when the tests pass
    on the file as it was plus the names the change adds."""
    name = _wire_name(target_file or target_path)
    if prior_status == "unplaced":
        return _PRIOR_UNPLACED_REASON.format(name=name)
    if prior_status == "unknown":
        return _PRIOR_UNKNOWN_REASON.format(name=name)
    if prior_status != "known":
        return ""
    prior = (workspace or {}).get(target_path or target_file)
    if prior is None:
        return _PRIOR_UNKNOWN_REASON.format(name=name)
    if code.rstrip() == prior.rstrip():
        # no test can fail on a prior equal to the candidate, so the control
        # could only say the same thing less exactly. Trailing whitespace is
        # ignored: gather strips the prior's body.
        return _CANDIDATE_UNCHANGED_REASON.format(name=name)
    if time.monotonic() >= deadline:
        return _ABLATION_BUDGET_REASON

    # The file exactly as it was, byte for byte: nothing is appended or
    # installed, so the control never changes how it behaves (#84: each
    # stub placement reviewed was shown to change it). A test counts when
    # it fails here. Recorded bound: a test that only refers to a name the
    # change adds (an import never called, ``callable``, ``hasattr``, a
    # bare mention) fails here without running the new code. The detector
    # below reports when that is all the tests do (``_hybrid``).
    # A suite that does not refer to the change at all passes here and
    # refuses.
    def control(source: str) -> tuple[bool, list[str]]:
        incomplete: list[str] = []
        failures, _total, _reason = _run_children(
            source,
            tests,
            workspace,
            target_file,
            timeout,
            [None] if children is None else children,
            target_path=target_path,
            deadline=deadline,
            incomplete=incomplete,
            stop_at_failure=True,
        )
        return len(failures) > len(incomplete), incomplete

    failed, incomplete = control(prior)
    if not failed:
        return _prior_verdict(False, incomplete, name)
    # The detector. INVARIANT: it never changes the verdict. From here on the
    # answer is "" (participates), exactly as without it; the hybrid run only
    # says, through ``additions``, that every test passes on the file as it
    # was plus the names the change adds. A hybrid that cannot be built, does
    # not load, fails a test, or gives no verdict (budget spent, unfinished
    # child) reports nothing.
    try:
        hybrid, names = _hybrid(code, prior, ask)
        if hybrid and additions is not None and _all_pass(*control(hybrid)):
            additions.extend(names)
    except Exception:  # a crash here must not cost the verdict
        return ""
    return ""


def _all_pass(some_test_failed: bool, incomplete: list[str]) -> bool:
    """Whether a control run gave a verdict for every test and none failed."""
    return not some_test_failed and not incomplete


def _prior_verdict(some_test_failed: bool, incomplete: list[str], name: str) -> str:
    """The prior control's reason: "" when some test failed on the file as
    it was; else the budget or unfinished reason when the run did not
    give a verdict for every test; else the tests pass there."""
    if some_test_failed:
        return ""
    if "budget" in incomplete:
        return _ABLATION_BUDGET_REASON
    if incomplete:
        return _PRIOR_UNFINISHED_REASON.format(name=name)
    return _PRIOR_PASSES_REASON.format(name=name)


def _participation_reason(
    code: str,
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    timeout: float,
    deadline: float,
    target_path: str,
    prior_status: str,
    children: list[str | None] | None = None,
    ask: str = "",
    additions: list[str] | None = None,
) -> str:
    """Both controls for a would-accept round, the empty one first (#171):
    a prior that does not load in the sandbox fails every test, so tests
    that never touch the target would pass the second control alone.
    ``children`` are the real run's isolated children (None: the real run
    was one process), and the prior control runs the same way."""
    return _ablation_reason(
        tests, workspace, target_file, timeout, deadline, target_path
    ) or _prior_reason(
        code,
        tests,
        workspace,
        target_file,
        timeout,
        deadline,
        target_path,
        prior_status,
        children,
        ask,
        additions,
    )


class _FailedTests:
    """Which isolated tests failed, as data for the tests-only prune.

    ``names`` holds a test only when its own child ran to a verdict and
    failed with at least one test counted. ``unattributed`` is set for every
    other failure (a class case, a load failure, a timeout, the budget, the
    isolation cap, a whole-file run), because a name list that hides those
    would let the prune believe it had accounted for every failure."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.unattributed = False


def _run_children(
    code: str,
    tests: str,
    workspace: dict[str, str] | None,
    target_file: str,
    timeout: float,
    children: list[str | None],
    *,
    control: bool = False,
    target_path: str = "",
    unprovided: list[str] | None = None,
    prior_status: str = "new",
    deadline: float | None = None,
    incomplete: list[str] | None = None,
    stop_at_failure: bool = False,
    failed: _FailedTests | None = None,
    ask: str = "",
    additions: list[str] | None = None,
) -> tuple[list[str], int, str]:
    """Run each isolated child in turn, stopping early once the aggregate
    wall budget across the suite is spent — the per-child timeout bounds
    one runaway test, this bounds the whole suite (review finding: 21
    children × per-child timeout is too much blocking time for an
    interactive serve). The budget check happens before spawning each
    child, not after, so the real worst case is budget + at most one
    per-child timeout (check-before-spawn slack), not the budget alone.

    A ``__cases__`` child that ran and found zero real TestCase tests is
    NOT a failure (#176 review round 1) UNLESS the runner also reports
    leaked classes: ``has_cases`` only means "a class exists in the
    file", not "it is a TestCase" — the runner's own real ``issubclass``
    check makes that call, and an empty result with no leak just means
    this file's classes are not TestCase subclasses. But an empty result
    WITH a leak (#176 review round 2, N-1) means the runner found a
    class it cannot execute at all — that is not "nothing to report", so
    it must not be swallowed by the empty-cases allowance. The verdict
    comes from the tests that actually ran; ``_run_sandboxed`` separately
    refuses when NOTHING ran at all.

    ``control`` (#171 runtime ablation): when every real child above
    passed, run ONE more child inside this SAME loop's budget — see
    ``_ablation_reason`` for its exact semantics, including the F2
    fail-closed budget guard. The third return value is that reason (""
    when the suite participates); never requested (``control=False``,
    e.g. an empty deliverable) or the real children already failed both
    also return "".

    ``deadline`` is the monotonic time the suite's budget ends; None starts
    a fresh budget now. ``incomplete``, when given, collects one entry per
    failure that is not a test's verdict ("budget" when the budget ran out,
    "unfinished" for a child that timed out, crashed or printed nothing
    readable), so a caller can tell those from tests that failed.
    ``stop_at_failure`` ends the run at the first test that failed (#84:
    the prior control needs only one).
    """
    budget = _aggregate_budget()
    end = time.monotonic() + budget if deadline is None else deadline
    n = len(children)
    failures: list[str] = []
    total = 0
    for i, only in enumerate(children):
        if time.monotonic() >= end:
            remaining = n - i
            failures.append(
                f"aggregate budget exhausted after {budget:g}s; "
                f"{remaining} of {n} tests not run"
            )
            if incomplete is not None:
                incomplete.append("budget")
            if failed is not None:
                failed.unattributed = True
            break
        (ok, report, n_tests, leaked, child_unprovided), finished = _run_child(
            code, tests, workspace, target_file, only, timeout, target_path
        )
        if unprovided is not None:
            unprovided.extend(child_unprovided)
        total += n_tests
        empty_cases_child = only == "__cases__" and n_tests == 0 and not leaked
        if not ok and not empty_cases_child:
            failures.append(report)
            if failed is not None:
                if only is not None and only != "__cases__" and finished and n_tests:
                    failed.names.append(only)
                else:
                    failed.unattributed = True
            if not finished and incomplete is not None:
                incomplete.append("unfinished")
            elif stop_at_failure:
                break

    participation_reason = ""
    if control and not failures:
        participation_reason = _participation_reason(
            code,
            tests,
            workspace,
            target_file,
            timeout,
            end,
            target_path,
            prior_status,
            children,
            ask,
            additions,
        )
    return failures, total, participation_reason


def _run_sandboxed(
    code: str,
    tests: str,
    workspace: dict[str, str] | None = None,
    target_file: str = "",
    target_path: str = "",
    unprovided: list[str] | None = None,
    prior_status: str = "new",
    failed: _FailedTests | None = None,
    ask: str = "",
    additions: list[str] | None = None,
) -> tuple[bool, str, int, str]:
    """Returns (tests_pass, report, n_tests, participation_reason) —
    ``unprovided``, when given, collects the fixture names the runner
    refused to provide (#182) across every child.

    ``participation_reason`` is "" unless the #171 ablation control (or its
    own budget guard, F2) refuses. It is always "" when the deliverable is
    empty (#166/#169 already refuse that; an ablation there is vacuous and
    would refuse every write-tests turn, #98) or when the real run itself
    already failed — the ablation only ever runs on the would-accept path.

    ``target_path`` (#184 mechanism 2) is the deliverable's REAL
    destination (nested directory included) — "" falls back to the flat
    ``target_file`` (the re-fix route's shape today).
    """
    timeout = _timeout()
    budget = _aggregate_budget()
    enumerated = _enumerate_tests(tests)
    if enumerated is None or (not enumerated[0] and not enumerated[1]):
        # F1 (review BLOCKER): this branch is NOT only "unparseable or
        # nothing enumerable" — `_enumerate_tests` also returns None for
        # ANY nested `test_*` def, which is every unittest.TestCase
        # method. That shape parses fine and regularly reaches the
        # would-accept path (9/55 recorded live suites, review), so it
        # needs the SAME ablation the isolated path gets below. #176 F8
        # (review round 2, N-1): the runner's own leak scan already
        # covers the genuinely-nothing-to-run half of this branch.
        start = time.monotonic()
        ok, report, n_tests, _leaked, whole_unprovided = _run_one(
            code, tests, workspace, target_file, None, timeout, target_path
        )
        if unprovided is not None:
            unprovided.extend(whole_unprovided)
        if not ok and failed is not None:
            failed.unattributed = True
        if not ok or not code.strip():
            return ok, report, n_tests, ""
        reason = _participation_reason(
            code,
            tests,
            workspace,
            target_file,
            timeout,
            start + budget,
            target_path,
            prior_status,
            ask=ask,
            additions=additions,
        )
        return ok, report, n_tests, reason

    names, has_cases = enumerated
    capped = len(names) > _MAX_ISOLATED_TESTS
    children: list[str | None] = list(names[:_MAX_ISOLATED_TESTS])
    if has_cases:
        children.append("__cases__")

    run_control = bool(code.strip())
    failures, total, participation_reason = _run_children(
        code,
        tests,
        workspace,
        target_file,
        timeout,
        children,
        control=run_control,
        target_path=target_path,
        unprovided=unprovided,
        prior_status=prior_status,
        failed=failed,
        ask=ask,
        additions=additions,
    )
    if capped:
        failures.append(f"…capped at {_MAX_ISOLATED_TESTS} isolated tests")
        if failed is not None:
            failed.unattributed = True

    # a load failure repeats identically in every child — report it once
    deduped = list(dict.fromkeys(failures))
    if deduped:
        return False, "; ".join(deduped), total, ""
    if total == 0:
        # #176 review round 1 INVARIANT: a file whose classes yield no
        # runnable tests is judged by its remaining tests (handled
        # above); a file with no runnable tests AT ALL refuses, same
        # reason the legacy path already gives.
        return False, "no test_* functions or TestCase classes found", 0, ""
    return True, "all passed", total, participation_reason


def _participation_kind(reason: str, name: str, prior_status: str) -> str:
    """Which refusal ``reason`` is, for the retry note (#84): "" when the
    round participates."""
    if not reason:
        return ""
    if reason == _NONPARTICIPATION_REASON:
        return "untouched_edit" if prior_status == "known" else "untouched"
    kinds = {
        _CANDIDATE_UNCHANGED_REASON: "unchanged",
        _PRIOR_PASSES_REASON: "prior_passes",
        _PRIOR_UNKNOWN_REASON: "prior_unknown",
        _PRIOR_UNPLACED_REASON: "prior_unplaced",
        _PRIOR_UNFINISHED_REASON: "prior_unfinished",
    }
    for template, kind in kinds.items():
        if reason == template.format(name=name):
            return kind
    return "budget" if reason == _ABLATION_BUDGET_REASON else "other"


def main() -> None:
    raw = sys.stdin.read().strip()
    data: dict[str, object] = {}
    try:
        envelope = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        envelope = None
    if isinstance(envelope, dict):
        data = _from_dependencies(envelope) or _payload(envelope)

    requirement = str(data.get("requirement", ""))
    code = str(data.get("code", ""))
    tests = str(data.get("tests", ""))
    raw_workspace = data.get("workspace")
    workspace = (
        {str(k): str(v) for k, v in raw_workspace.items()}
        if isinstance(raw_workspace, dict)
        else {}
    )
    target_file = str(data.get("target_file", ""))
    # #184 mechanism 2: the deliverable's REAL destination (nested
    # directory included) — absent on the re-fix route today, which falls
    # back to the flat target_file unchanged (_materialize/_run_sandboxed
    # both treat "" the same way).
    target_path = str(data.get("target_path", ""))
    # #84: the user's own words (gather's request.ask), "" when absent
    ask = str(data.get("ask", ""))
    raw_prior_surface = data.get("prior_surface")
    prior_surface = (
        [str(name) for name in raw_prior_surface]
        if isinstance(raw_prior_surface, list)
        else []
    )

    # #182 slice B-1 (review F1 rework): a deterministic fact about the
    # deliverable's own source, computed ALONGSIDE the real run below —
    # never instead of it. No fake tests_pass/n_tests; the accept gate
    # ANDs this in as a fourth input and composes the refusal sentence.
    surface_missing = _surface_missing_names(code, prior_surface)

    # #184 A2: a workspace entry that root-resolution could not place in
    # the sandbox (survives absolute, or would escape it) — same
    # never-fake-the-verdict precedent as surface_missing above.
    workspace_unplaced = _unplaceable_workspace_files(workspace)

    tests_sanitized = tests_excised = tests_removals_guarded = 0
    tests_raises_rewritten = tests_imports_injected = 0
    if not data.get("existing_tests"):
        # the repairs below are for MODEL-written tests; an existing-tests
        # round (#182) runs the user's file exactly as written, the bytes
        # existing_spec already ran
        tests, tests_sanitized = _sanitize_tests(tests)
        tests, tests_excised = _excise_unbound_callable_tests(tests, code)
        tests, tests_removals_guarded = _guard_unconditional_removals(tests, code)
        tests, tests_raises_rewritten = _rewrite_inverted_expectations(tests)
        tests, tests_imports_injected = _inject_test_imports(tests, code)

    # #84: what gather knows of the target as it was ("known" / "unknown" /
    # "new"). Absent on the re-fix and tests-only routes, and ignored for an
    # existing-tests round: the user's tests are the spec, and a flake on
    # the prior must not discard them.
    prior_status = (
        "new" if data.get("existing_tests") else str(data.get("prior_status", "new"))
    )
    if prior_status == "unknown" and data.get("prior_unknown_kind") == "unplaced":
        # gather's unknown splits on which reason is true
        prior_status = "unplaced"

    unprovided: list[str] = []
    failed = _FailedTests()
    additions: list[str] = []
    tests_pass, report, n_tests, participation_reason = _run_sandboxed(
        code,
        tests,
        workspace,
        target_file,
        target_path,
        unprovided,
        prior_status,
        failed,
        ask,
        additions,
    )
    kind = _participation_kind(
        participation_reason, _wire_name(target_file or target_path), prior_status
    )

    print(
        json.dumps(
            {
                "requirement": requirement,
                "code": code,
                "tests": tests,
                "tests_pass": tests_pass,
                "n_tests": n_tests,
                "tests_sanitized": tests_sanitized,
                "tests_excised": tests_excised,
                "tests_removals_guarded": tests_removals_guarded,
                "tests_raises_rewritten": tests_raises_rewritten,
                "tests_imports_injected": tests_imports_injected,
                "report": report,
                "participates": not participation_reason,
                "participation_reason": participation_reason,
                # #84: only when true, so every other output is unchanged;
                # tells the retry note that the CODE has to move
                **({"candidate_unchanged": True} if kind == "unchanged" else {}),
                # #84: which refusal it was, only when there is one, so each
                # retry note can be true of its case
                **({"participation_kind": kind} if kind else {}),
                "target_file": target_file,
                "surface_missing": surface_missing,
                "workspace_unplaced": workspace_unplaced,
                # #182: only when there are some, so every other output
                # stays byte-identical
                **(
                    {"fixtures_unprovided": sorted(set(unprovided))}
                    if unprovided
                    else {}
                ),
                # #84 detector: only when every test passes on the file as it
                # was plus the names the change adds; never part of a verdict
                **({"only_additions_tested": additions} if additions else {}),
                # only when some isolated test failed, so every other output
                # stays byte-identical; names are for the tests-only prune,
                # which must not read them out of the human report
                **({"failed_tests": failed.names} if failed.names else {}),
                # and only beside names: some other failure was not a named
                # test, so the names are not the whole story
                **(
                    {"failures_unattributed": True}
                    if failed.names and failed.unattributed
                    else {}
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
