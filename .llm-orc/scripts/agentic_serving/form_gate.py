#!/usr/bin/env python3
"""Serving marshal — form-gate node (deterministic destination-validity).

Applies the cheapest rung of the verification ladder: a deliverable must parse
as what its destination path claims. A ``.py`` deliverable must ``ast.parse``;
a ``.json`` deliverable must load. A deliverable that does not parse is refused
before it reaches the client (scenarios.md "form-gate refuses a deliverable
that does not parse as its path claims"; ADR-046 §1, ADR-035 re-home). Passes
the shaped deliverable through with a ``valid`` verdict; a non-build turn is
inert here (nothing to parse).
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
import sys


def _deps(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data.get("dependencies", {}) if isinstance(data, dict) else {}


def _response(dep: object) -> str:
    # A failed or skipped dependency (fail-closed-composition rule 2) is
    # now present with an explicit "response": None rather than vanishing
    # from the dependencies dict — dict.get's default only covers an
    # ABSENT key, so a bare ``.get("response", "")`` still hands `None`
    # through here on a present-but-null value. _readable_shape already
    # catches the resulting TypeError, but the accessor should not rely
    # on that.
    return (dep.get("response") or "") if isinstance(dep, dict) else ""


def _validity(file: str, content: str) -> tuple[bool, str]:
    if file.endswith(".py"):
        try:
            ast.parse(content)
        except SyntaxError as error:
            return False, f"deliverable for {file} is not valid Python: {error}"
        return True, "ok"
    if file.endswith(".json"):
        try:
            json.loads(content)
        except json.JSONDecodeError as error:
            return False, f"deliverable for {file} is not valid JSON: {error}"
        return True, "ok"
    return True, "ok"


_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_TESTS_BASENAME_RE = re.compile(r"^test_[^/]*\.py$")
_LABEL_CAP = 80


def _label(path: str) -> str:
    """A path as a refusal reason may show it: control characters replaced
    and the length bounded, so a hostile path cannot forge lines or bloat
    the reply."""
    clean = "".join("?" if ord(ch) < 32 or ord(ch) == 127 else ch for ch in path)
    return clean if len(clean) <= _LABEL_CAP else clean[:_LABEL_CAP] + "..."


def _path_problem(path: str) -> str:
    """Why ``path`` may not be a destination on a multi-file turn, or ``""``.

    A destination is a plain relative path under the workspace: no control
    characters or newlines (they forge history blocks), no leading ``/`` or
    ``~`` or drive letter, no ``..`` segment, no backslash, and it names a
    file, not a directory."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        return "has a control character"
    if path.startswith(("/", "~")) or _DRIVE_RE.match(path) or "\\" in path:
        return "is not a relative path"
    if ".." in path.split("/"):
        return "leaves the workspace"
    if path.endswith("/"):
        return "names a directory"
    return ""


def _same_file_key(path: str) -> str:
    """Two spellings of one file on a case-insensitive filesystem share a
    key: ``./`` prefixes, repeated slashes and case are folded away."""
    return posixpath.normpath(path).casefold()


def _deliverables_validity(deliverables: object) -> tuple[bool, str]:
    """Judge every entry of a multi-file outcome (#123): each must name a
    safe relative path, carry content, and parse as the file type its path
    claims; the tests file is ``test_*.py``; no two entries are one file.
    The first problem refuses the whole turn, so no file ships alone."""
    if not isinstance(deliverables, list) or not deliverables:
        return False, "the deliverables list is unreadable"
    seen: dict[str, str] = {}
    for index, entry in enumerate(deliverables):
        file = entry.get("file") if isinstance(entry, dict) else None
        content = entry.get("content") if isinstance(entry, dict) else None
        if not isinstance(file, str) or not file.strip():
            return False, "a deliverable has no destination path"
        problem = _path_problem(file)
        if problem:
            return False, f"deliverable path {_label(file)} {problem}"
        if index > 0 and not _TESTS_BASENAME_RE.match(file.rsplit("/", 1)[-1]):
            return False, f"the tests path {_label(file)} is not a test_*.py file"
        key = _same_file_key(file)
        if key in seen:
            return (
                False,
                f"{_label(file)} and {_label(seen[key])} are the same file",
            )
        seen[key] = file
        if not isinstance(content, str) or not content.strip():
            return False, f"deliverable for {_label(file)} is empty"
        valid, reason = _validity(file, content)
        if not valid:
            return valid, reason
    return True, "ok"


def _readable_shape(dep: object) -> dict | None:
    """The shape node's output, or ``None`` when it cannot be read (#155).

    Positive recognition. ``shape.main`` has a single ``print`` and no
    early return, so ``build`` and ``content`` are on every healthy path,
    build and non-build alike. The engine's wrap for a dead serving node
    carries ``success``/``data``/``error``/``agent_requests`` instead —
    disjoint from those — so this discriminates without a denylist of
    failure shapes, which is the point: an unknown failure shape must
    fail closed rather than sail past.

    The old code degraded an unreadable shape to ``{}``, which defaulted
    to ``build: false`` and reported ``valid: true``. That is how a
    crashed shape reached the client as an empty success.
    """
    try:
        parsed = json.loads(_response(dep))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if "build" not in parsed or "content" not in parsed:
        return None
    return parsed


def main() -> None:
    deps = _deps(sys.stdin.read().strip())
    shaped = _readable_shape(deps.get("shape", {}))
    node_failed = ""
    if shaped is None:
        shaped = {}
        node_failed = "the shape node returned unreadable output"

    build = bool(shaped.get("build", False))
    file = str(shaped.get("file", "solution.py"))
    content = str(shaped.get("content", ""))

    deliverables = shaped.get("deliverables")
    if not build:
        valid, reason = True, "ok"
    elif shaped.get("deliverables_refused"):
        valid, reason = False, str(shaped["deliverables_refused"])
    elif deliverables is not None:
        valid, reason = _deliverables_validity(deliverables)
    else:
        valid, reason = _validity(file, content)

    print(
        json.dumps(
            {
                "build": build,
                "file": file,
                "content": content,
                "valid": valid,
                "reason": reason,
                # Pass the accept-gate verdict through to emit unchanged (the
                # form-gate is the cheaper syntax rung; the accept gate ran in the
                # build shape). ``None`` when the seat carries no verdict.
                "accept": shaped.get("accept"),
                "accept_reason": str(shaped.get("accept_reason", "")),
                # Pass the per-seat admission verdict through unchanged (WP-E8;
                # a different granularity from accept — the two compose).
                "seat_admitted": shaped.get("seat_admitted"),
                "seat_contract_reason": str(shaped.get("seat_contract_reason", "")),
                "needs_files": shaped.get("needs_files", []),
                "read_failed": str(shaped.get("read_failed", "")),
                "needs_run": str(shaped.get("needs_run", "")),
                "needs_glob": str(shaped.get("needs_glob", "")),
                "glob_failed": str(shaped.get("glob_failed", "")),
                # #144 serve-native self-reference: rides the routing decision.
                "needs_self_files": shaped.get("needs_self_files", []),
                # #121 content-grep: rides the routing decision.
                "needs_grep": str(shaped.get("needs_grep", "")),
                "picked": str(shaped.get("picked", "")),
                "not_grounded": str(shaped.get("not_grounded", "")),
                "not_grounded_reason": str(shaped.get("not_grounded_reason", "")),
                "recall_answer": str(shaped.get("recall_answer", "")),
                # Review round 2 new blocker 2: pass through unchanged —
                # emit selects the build-scoped vs plain refused prefix.
                "is_build_ask": bool(shaped.get("is_build_ask", False)),
                # #152 fail-closed routing: pass through unchanged — emit
                # refuses on it before every other outcome.
                "routing_failed": str(shaped.get("routing_failed", "")),
                # #155: this node's own read of shape. Threaded rather than
                # refused here, because form_gate does not own the terminal.
                "node_failed": node_failed,
                # #155: shape's read of the seat-side gate, passed through
                # unchanged. A different kind of failure from node_failed —
                # emit consumes it on the BUILD branch only.
                "seat_gate_failed": str(shaped.get("seat_gate_failed", "")),
                # #174: shape's read of the seat dep itself, passed through
                # unchanged — emit consumes it exactly where content ships.
                "seat_failed": str(shaped.get("seat_failed", "")),
                # #123: the files of a multi-file outcome, judged above;
                # absent on a single-file turn.
                **({"deliverables": deliverables} if deliverables is not None else {}),
                # tests a tests-only round left out, passed through unchanged
                # for emit to state; absent on every other turn
                **(
                    {"tests_dropped": shaped["tests_dropped"]}
                    if shaped.get("tests_dropped")
                    else {}
                ),
                # names an edit adds that its tests check alone, likewise
                **(
                    {"only_additions_tested": shaped["only_additions_tested"]}
                    if shaped.get("only_additions_tested")
                    else {}
                ),
                # existing tests the edit breaks or could not be checked on
                **(
                    {"existing_tests": shaped["existing_tests"]}
                    if shaped.get("existing_tests")
                    else {}
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
