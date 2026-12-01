#!/usr/bin/env python3
"""build-gated gather node — assemble the accept-gate contract (WP-D8).

Reads the test_writer and code_writer sub-ensemble outputs plus the turn's
criteria (the node's base input), peels the nested ensemble envelopes, strips
code fences, and emits the flat ``{requirement, code, tests}`` the accept
executor verifies. Tests-first: the tests come from test_writer (authored from
the criteria) and the code from code_writer (built against those tests).

Emits JSON: {requirement, code, tests}
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import ast
import json
import re
import sys

import _helpers
from _helpers import RENDER_CUT_LINE as _RENDER_CUT_LINE
from _helpers import column_lines as _column_lines
from _helpers import dotted_module_name as _dotted_module_name
from _helpers import fold_workspace as _fold_workspace
from _helpers import held_split as _held_split
from _helpers import held_tests as _held_tests
from _helpers import payload as _payload
from _helpers import public_top_level_names as _public_top_level_names
from _helpers import resolve_workspace_entries as _resolve_workspace_entries
from _helpers import response as _response
from _helpers import split_request as _split_request
from _helpers import terminal as _terminal
from _helpers import workspace_entries as _workspace_entries


def _trim_to_parse(code: str, max_drops: int = 10) -> str:
    """Drop trailing non-parsing lines (bounded) — seat models sometimes leave
    a prose usage line inside the fence. Valid code returns byte-identical;
    if nothing parses within the bound, return the original unchanged."""
    lines = code.splitlines()
    for drop in range(min(max_drops, len(lines)) + 1):
        candidate = "\n".join(lines[: len(lines) - drop]).rstrip()
        if not candidate:
            break
        try:
            ast.parse(candidate)
        except SyntaxError:
            continue
        return candidate if drop else code
    return code


def _extract_code(text: str) -> str:
    return _trim_to_parse(_helpers.extract_code(text, drop_test_blocks=True))


def _extract_tests(text: str) -> str:
    fenced = _helpers.extract_code(text)
    if fenced != text.strip():
        return fenced
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("def test_", "import ", "from ")):
            return "\n".join(lines[i:]).strip()
    return text.strip()


# The deliverable's destination named in the turn (mirrors classify's file
# extraction) — the executor shadows a stale workspace copy at this name.
_FILE_RE = re.compile(
    r"\b([\w./-]+\.(?:py|js|ts|jsx|tsx|json|md|txt|ya?ml|sh|go|rs|java|c|cpp|h))\b"
)

# The shared file-block grammar and workspace reader now live in
# _helpers.py (#184 mechanism 1: one workspace reader, relative-path
# keyed, shared by accept_gather, tests_gather, and refix_gather). Kept as
# module attributes here for the existing direct-import test surface
# (``from accept_gather import _workspace``).
_FILE_HEADER_RE = _helpers._FILE_HEADER_RE


def _workspace(context: str) -> dict[str, str]:
    """{relative path: body} for the sandbox (#184 mechanism 1) — the
    last block for a given path wins; a header's own client-relative path
    is the key, not its basename, so two files sharing a basename in
    different directories no longer conflate."""
    return _fold_workspace(_workspace_entries(context))


def _top_level_defs(text: str) -> frozenset[str]:
    """Function/class names bound at MODULE level of ``text``, or empty when
    it doesn't parse."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return frozenset()
    return frozenset(
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def _inject_workspace_imports(
    text: str,
    workspace: dict[str, str],
    candidate_defined: frozenset[str] = frozenset(),
) -> str:
    """Prepend imports for workspace-module names a deliverable uses but never
    imports (a common small-model omission caught by the accept gate).

    ``candidate_defined`` (#171, WA-2b): names the CANDIDATE deliverable
    already binds at module level — never a re-injection target, on either
    call site. Without this, a bare-name test reference that would have
    bound the deliverable got rebound to a workspace module by the injected
    import (the runner execs code THEN tests into one shared namespace, so
    the import always wins), retargeting the gate at the workspace's copy
    regardless of whether the candidate was right or wrong.

    The module name is the DOTTED path (#184 A6, ``_dotted_module_name``):
    a nested workspace file's basename-minus-extension alone
    (``todo/util.py`` -> ``todo/util``) is never a valid identifier, so
    before this the injector silently stopped firing exactly for the
    package shape this arc exists to support.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    defined = _top_level_defs(text)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    prelude: list[str] = []
    for filename, body in workspace.items():
        module = _dotted_module_name(filename)
        if not module or not all(part.isidentifier() for part in module.split(".")):
            continue
        already_imported = f"import {module}" in text or f"from {module} import" in text
        if already_imported:
            continue
        exported = _top_level_defs(body)
        missing = sorted((used - defined - candidate_defined) & exported)
        if missing:
            prelude.append(f"from {module} import {', '.join(missing)}")
    return "\n".join(prelude) + "\n" + text if prelude else text


def _prior_body(
    entries: list[tuple[str, str]], target_file: str, target_path: str
) -> str:
    """The prior body to check the deliverable's surface against (#182
    slice B-1), or "" when it cannot be determined without guessing.

    Review F3 fix (wrong-reject): two files can share a basename in
    different directories (``todo/storage.py`` and ``lib/storage.py``) —
    ``_workspace``'s {basename: body} mapping keys by basename alone, so
    whichever block was rendered LAST silently won, regardless of which
    file the ask actually named. When the ask names a real directory
    component (``target_path`` contains ``/``), the matching block is the
    one whose FULL rendered path equals it exactly — never conflated with
    a same-basename file elsewhere. Otherwise (a bare-basename ask) fall
    back to basename matching, but ONLY when exactly one block shares that
    basename; two (or more) same-named files in different directories
    then yield "" — a named bound (recorded in the design brief) rather
    than a guess at which one the ask means."""
    if not target_file:
        return ""
    if "/" in target_path:
        path_matches = [body for path, body in entries if path == target_path]
        return path_matches[-1] if path_matches else ""
    name_matches = [
        body for path, body in entries if path.rsplit("/", 1)[-1] == target_file
    ]
    return name_matches[0] if len(name_matches) == 1 else ""


def _prior_surface(
    entries: list[tuple[str, str]], target_file: str, target_path: str
) -> list[str]:
    """The target file's PRIOR public top-level names (#182 slice B-1),
    when its prior body is visible in the rendered context — a
    conversation-written ``[wrote <path>]`` block or a client ``[read
    <path>]`` block (see ``_prior_body`` for how the matching block is
    chosen). Empty when no prior is visible, the match is ambiguous, or
    the prior does not parse — the gate must never refuse over
    indeterminate surface."""
    prior_body = _prior_body(entries, target_file, target_path)
    if not prior_body:
        return []
    try:
        tree = ast.parse(prior_body)
    except SyntaxError:
        return []
    return _public_top_level_names(tree)


def _established_root(context: str) -> str | None:
    """The root a complete, usable listing places paths under: its common
    directory, "" when its paths are already relative, or None when there
    is no such listing (then no root is known, and two spellings that are
    suffixes of each other cannot be told apart)."""
    if not _helpers.listing_is_established(context):
        return None
    root = _helpers.glob_listing_root(context)
    if root:
        return root
    paths = _helpers._glob_listing_paths(context)
    return "" if paths and not any(p.startswith("/") for p in paths) else None


def _relation(path: str, target: str, established: bool) -> str:
    """Whether a root-relative ``path`` (a workspace key, a rendered or a
    listed path, each placed as the sandbox places it) is the file
    ``target`` names: "same", "other", or "unsure" (#84 review S1/R1).

    Two paths are the same file only when equal. Under an established
    listing root, a path that is a shorter component suffix of the target
    may still be it (the listing's root can sit one level too deep when
    every listed file shares a directory); a longer one is another file,
    since the real root is never deeper than the listing's. With no
    established root, any component-suffix relation either way is
    "unsure". An absolute target (no established root stripped it) is never
    "same": the sandbox places files by root-relative keys."""
    if path == target and not target.startswith("/"):
        return "same"
    parts, wanted = path.split("/"), target.split("/")
    shorter = len(parts) <= len(wanted) and wanted[-len(parts) :] == parts
    longer = len(parts) > len(wanted) and parts[-len(wanted) :] == wanted
    if established:
        return "unsure" if shorter else "other"
    return "unsure" if shorter or longer else "other"


def _placed(path: str, root: str) -> str:
    """A rendered or listed path as the sandbox places it: a leading ``./``
    dropped and ``root`` stripped when it is under it."""
    while path.startswith("./"):
        path = path[2:]
    return _helpers._relative_to_root(path, root)


def _sandbox_root(context: str, target_path: str) -> str:
    """The root the workspace reader strips off absolute headers (the
    established listing's, or a guess when there is none); "" when every
    header is relative."""
    raw = _helpers.raw_workspace_entries(context)
    abs_paths = [path for path, _ in raw if path.startswith("/")]
    if not abs_paths:
        return _established_root(context) or ""
    root, _rule = _helpers._resolve_root(raw, abs_paths, target_path, context)
    return root


def _relative_target(target_path: str, context: str) -> str:
    """An absolute target with the established listing root stripped off,
    so it compares (and is placed) as the root-relative key it is; any
    other target unchanged."""
    root = _established_root(context)
    if root and target_path.startswith(root + "/"):
        return target_path[len(root) + 1 :]
    return target_path


def _target_from(ask: str) -> str:
    """The first file the ask names; an absolute path keeps its leading
    slash (``_FILE_RE`` alone drops it), so it compares as absolute."""
    match = _FILE_RE.search(ask)
    if match is None:
        return ""
    found = match.group(1)
    start = match.start(1)
    if start > 0 and ask[start - 1] == "/":
        before = ask[: start - 1]
        if not before or before[-1] in " \t\r\n\"'`(),;":
            return "/" + found
    return found


def _latest_renderings(context: str, root: str) -> dict[str, bool]:
    """{placed path: whether its latest rendering is whole}."""
    whole_by_path: dict[str, bool] = {}
    for line in _column_lines(context):
        header = _FILE_HEADER_RE.match(line)
        if header:
            whole_by_path[_placed(header.group(1), root)] = not header.group(2)
    return whole_by_path


def _prior_status(
    context: str, workspace: dict[str, str], target_path: str
) -> tuple[str, str]:
    """What the gate knows of the target file as it was before this turn
    (#84): (status, why) where status is one of three states and ``why``
    says, for ``unknown``, which reason is true.

    ``known``: the target is a workspace key whose latest rendering is
    whole (``[wrote]`` and ``[read]`` count alike), so the executor can run
    the tests against it. ``unknown`` with ``cut``: the file is there but
    the gate cannot say what it held: its latest rendering was cut
    (truncated, oversize, failed, over-budget: the last also marks a write
    the caller's cap could not afford) or a listing shows it with no whole
    block. ``unknown`` with ``unplaced``: whether the target is a file
    already in the workspace cannot be told: a workspace, rendered or listed
    path is a suffix of it, or it of them, with no root to say they differ
    (see ``_relation``), or the caller cut the rendering
    (``RENDER_CUT_LINE``) and the target is not in view while no complete
    listing settles it. ``new``: none of these; a file on disk that was
    never listed or read counts as new, as it always has."""
    if not target_path:
        return "new", ""
    established = _established_root(context) is not None
    root = _sandbox_root(context, target_path)
    renderings = _latest_renderings(context, root)
    listed = [_placed(p, root) for p in _helpers._glob_listing_paths(context)]
    relation = {
        path: _relation(path, target_path, established)
        for path in {*workspace, *renderings, *listed}
    }
    if any(not renderings[p] for p in renderings if relation[p] == "same"):
        return "unknown", "cut"
    unsure = [path for path, how in relation.items() if how == "unsure"]
    if target_path in workspace:
        # the ask spells a key exactly; with no root, another key or
        # rendering deeper down with the same tail may still be the file the
        # ask means (a listing only says a file exists: the key is it)
        deeper = [
            p
            for p in unsure
            if (p in workspace or p in renderings)
            and p.count("/") > target_path.count("/")
        ]
        return ("unknown", "unplaced") if deeper else ("known", "")
    if unsure:
        return "unknown", "unplaced"
    if any(relation[p] == "same" for p in listed):
        return "unknown", "cut"
    cut = any(line == _RENDER_CUT_LINE for line in _column_lines(context))
    if cut and not established:
        return "unknown", "unplaced"
    return "new", ""


def _target_path(request: _helpers.Request) -> str:
    """The file the round writes, as a root-relative path: the routed
    destination when classify placed one, else the ask's own file."""
    routed = _helpers.routed_file(request.context)
    named = routed or _target_from(request.ask)
    return _relative_target(named, request.context)


def round_prior_status(round_input: str) -> tuple[str, str]:
    """(status, why) of the round input's target, as ``gather`` reports
    ``prior_status`` and ``prior_unknown_kind``. Shared with the round
    router, which decides on the same answer."""
    request = _split_request(round_input)
    target_path = _target_path(request)
    entries, _rule = _resolve_workspace_entries(request.context, target_path)
    return _prior_status(request.context, _fold_workspace(entries), target_path)


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    round_input = str(payload.get("input_data", ""))
    request = _split_request(round_input)
    context, requirement = request.context, request.requirement
    deps = payload.get("dependencies", {})
    if not isinstance(deps, dict):
        deps = {}

    # held round (issue #100): no test_writer seat — the carry's sentinel
    # block IS the spec; strip it from the requirement the verifiers echo.
    # A fresh round with test_writer output never takes this path, so a
    # sentinel in user text worst-cases into a reject, never a wrong accept.
    # The marker and the existing-tests note count only as column-0 lines
    # after the ask (#84 review B2, B-B): foreign text is embedded indented.
    tests_terminal = _terminal(_response(deps.get("test_writer", {})))
    split = _held_split(round_input)
    held = not tests_terminal.strip() and split is not None
    held_block = ""
    existing_tests = False
    if held and split is not None:
        # #182: the held tests are the workspace's own, not a prior round's
        existing_tests = split.existing_tests
        after_ask = len(round_input) - len(request.after)
        requirement = (request.ask + split.before[after_ask:]).strip()
        held_block = split.after

    # #184 A1 rework: the ask's own named destination is a root-resolution
    # hint (rule b) — computed BEFORE the workspace so a lone absolute
    # header naming the file the turn is about to edit recovers its real
    # directory instead of falling all the way to a bare basename. Read
    # from the ask alone: a carried report is model-written (#84 review B2).
    # #84: the file the turn writes, when classify routed it somewhere the
    # ask does not name; else the ask's own file
    target_path = _target_path(request)
    target_file = target_path.rsplit("/", 1)[-1] if target_path else ""

    entries, workspace_root_rule = _resolve_workspace_entries(context, target_path)
    workspace = _fold_workspace(entries)

    if held:
        fenced = _held_tests(held_block)
        tests = _extract_tests(held_block) if fenced is None else fenced
    else:
        tests = _extract_tests(tests_terminal)
    code = _extract_code(_terminal(_response(deps.get("code_writer", {}))))
    candidate_defined = _top_level_defs(code)
    if not existing_tests:
        # the user's own file runs as written (#182)
        tests = _inject_workspace_imports(tests, workspace, candidate_defined)
    code = _inject_workspace_imports(code, workspace, candidate_defined)

    prior_surface = _prior_surface(entries, target_file, target_path)
    prior_status, prior_unknown_kind = _prior_status(context, workspace, target_path)

    print(
        json.dumps(
            {
                "requirement": requirement,
                # #84: the user's own words only, without the retry notes and
                # carried blocks the requirement gains after it
                "ask": request.ask,
                "code": code,
                "tests": tests,
                "held": held,
                # only when true, so every other round's output is unchanged
                **({"existing_tests": True} if existing_tests else {}),
                "workspace": workspace,
                "workspace_root_rule": workspace_root_rule,
                "target_file": target_file,
                "target_path": target_path,
                "prior_surface": prior_surface,
                "prior_status": prior_status,
                # #84: which unknown reason is true, only when unknown
                **(
                    {"prior_unknown_kind": prior_unknown_kind}
                    if prior_unknown_kind
                    else {}
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
