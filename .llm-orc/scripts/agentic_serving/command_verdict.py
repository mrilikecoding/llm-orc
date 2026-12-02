#!/usr/bin/env python3
"""run-command shape, verdict node: the client's answer to the reply text.

Reads the select node's choice and the run node's result. A pytest run is
read by run_verdict's own parser, so "run the tests" gets the same reply it
always did; a ruff run has its own reader. An ask that selected no command, a
client's answer that does not match the call that was issued, a command the
client did not find and a refused permission each get their own sentence.
Fully deterministic, zero model calls.
"""

# /// llm-orc
# files = ["_helpers.py", "run_verdict.py"]
# ///

from __future__ import annotations

import json
import re
import sys
from typing import Any

from run_verdict import _verdict as _pytest_verdict

# What the caller's [ran] rendering keeps of a run's output: the tail, so
# pytest's summary line survives. Mirrors _RUN_OUTPUT_CAP in the caller.
_OUTPUT_CAP = 4096
_MISMATCH_MARK = "does not match the call that was issued"
_NOT_FOUND_RE = re.compile(r"command not found|not found:|no such file", re.IGNORECASE)
# ruff's summary lines are whole lines: the pass line, or ``Found N error(s).``.
# Anything that quotes either (a finding's source context, a printed string)
# is not one. A run that failed instead of linting prints one of: ``ruff
# failed`` with ``Cause:`` lines (config or I/O), ``error: ...`` (bad
# arguments), or a Python traceback. Any of those voids a pass line.
_RUFF_PASS_RE = re.compile(r"^All checks passed![ \t\r]*$", re.MULTILINE)
_RUFF_FOUND_RE = re.compile(r"^Found (\d+) errors?\.[ \t\r]*$", re.MULTILINE)
_RUFF_FAILED_RE = re.compile(
    r"^(?:ruff failed|error: .*|Traceback \(most recent call last\):)$",
    re.MULTILINE,
)
# A ruff finding opens one of two ways: ``path:line:col: CODE message`` (the
# concise format, and the full format before ruff 0.12), or ``CODE message``
# with the location on the next line, `` --> path:line:col``.
_RUFF_CONCISE_RE = re.compile(r"^\S+:\d+:\d+: [A-Z]+\d+ ")
_RUFF_CODE_RE = re.compile(r"^([A-Z]+\d+ .*)$")
_RUFF_ARROW_RE = re.compile(r"^\s*--> (\S+:\d+:\d+)$")
_MAX_FINDINGS = 5
_WHOLE = "ruff check ."


def _dep(deps: dict[str, Any], name: str) -> dict[str, Any]:
    dep = deps.get(name)
    return dep if isinstance(dep, dict) else {}


def _json(text: Any) -> dict[str, Any]:
    try:
        data = json.loads(text) if isinstance(text, str) else None
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _body(output: str) -> tuple[str, str]:
    """The run output as the block grammar kept it: (variant, body). Blank
    lines are empty, a long output keeps its tail from a whole line."""
    text = "\n".join(
        line if line.strip() else "" for line in (output or "").strip().splitlines()
    ).strip()
    if not text:
        return "failed", ""
    if len(text) <= _OUTPUT_CAP:
        return "", text
    text = text[-_OUTPUT_CAP:]
    cut = text.find("\n")
    return "truncated", (text[cut + 1 :] if cut >= 0 else text).strip()


def _pytest(command: str, output: str) -> str:
    variant, body = _body(output)
    detail = "empty run result" if variant == "failed" else ""
    return _pytest_verdict(" ".join(command.split()), variant, detail, body)


def _ruff_findings(body: str) -> list[str]:
    """Each finding as one ``path:line:col: CODE message`` line."""
    lines = body.splitlines()
    findings: list[str] = []
    for index, line in enumerate(lines):
        if _RUFF_CONCISE_RE.match(line):
            findings.append(line)
            continue
        code = _RUFF_CODE_RE.match(line)
        arrow = (
            _RUFF_ARROW_RE.match(lines[index + 1]) if index + 1 < len(lines) else None
        )
        if code and arrow:
            findings.append(f"{arrow.group(1)}: {code.group(1)}")
    return findings


def _ruff(command: str, output: str) -> str:
    _, body = _body(output)
    # a whole-project run says so, so a target the ask named in a word is never silent
    ran = f"Ran `{command}`" + (" (the whole project)" if command == _WHOLE else "")
    if not body:
        return f"{ran}, but it printed nothing."
    found = _RUFF_FOUND_RE.search(body)
    if _RUFF_PASS_RE.search(body) and not found and not _RUFF_FAILED_RE.search(body):
        return f"{ran}: all checks passed."
    if found:
        count = int(found.group(1))
        lines = _ruff_findings(body)
        noun = "error" if count == 1 else "errors"
        text = f"{ran}: found {count} {noun}."
        return "\n".join([text, *lines[:_MAX_FINDINGS]]) if lines else text
    if _NOT_FOUND_RE.search(body):
        return f"{ran}, but ruff was not found on the client."
    if "rejected permission" in body.lower():
        return f"The ruff run was not permitted by the client (`{command}`)."
    tail = "\n".join(body.splitlines()[-10:])
    return f"{ran}, but could not read a ruff summary. Output tail:\n{tail}"


_READERS = {"pytest": _pytest, "ruff_check": _ruff}


def verdict(deps: dict[str, Any]) -> str:
    selected = _json(_dep(deps, "select").get("response"))
    if not selected.get("ok"):
        reason = selected.get("reason") or "the ask could not be read"
        return f"Nothing was run: {reason}."
    run = _dep(deps, "run")
    done = _json(run.get("response"))
    if not done.get("done"):
        error = str(run.get("error") or "no answer")
        if _MISMATCH_MARK in error:
            return (
                "The client's answer does not match the command that was "
                "issued, so nothing was reported."
            )
        return f"The command could not be run: {error}"
    command = str(done.get("command", ""))
    return _READERS[str(selected["command"])](command, str(done.get("output", "")))


def main() -> None:
    data = _json(sys.stdin.read().strip())
    deps = data.get("dependencies")
    primary = verdict(deps if isinstance(deps, dict) else {})
    print(json.dumps({"status": "ok", "primary": primary}))


if __name__ == "__main__":
    main()
