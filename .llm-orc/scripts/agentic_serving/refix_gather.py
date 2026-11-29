#!/usr/bin/env python3
"""re-fix gather node — assemble the re-fix candidate (rung 2, convergent-fix
design, docs/plans/2026-07-12-convergent-fix-design.md).

Splits classify's dispatch_input into {prior_code, failure_body,
visible_test, target_file, task} and attempts the ONE pinned deterministic
string-literal edit — the narrow, safe case where a
``pytest.raises(..., match=...)`` mismatch names both the expected pattern
and the actual raised message in the captured output. When the failure
isn't that exact shape, or the actual value can't be unambiguously located
in the prior code, ``needs_model_edit`` signals the fallback (fails CLOSED
to the model edit rather than guess).
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import json
import re
import sys

from _helpers import PRIOR_CODE_MARKER as _PRIOR_CODE_MARKER
from _helpers import column_lines as _column_lines
from _helpers import fold_workspace as _fold_workspace
from _helpers import latest_ran_block as _latest_ran_block
from _helpers import payload as _payload
from _helpers import resolve_workspace_entries as _resolve_workspace_entries
from _helpers import split_request as _split_request
from _helpers import unembed_block as _unembed_block

# The narrow, safe pinnable case (turn 13's exact shape, confirmed against
# a real pytest run): pytest.raises(..., match=...) states both the
# expected pattern and the actual raised message in its own failure text —
# no need to re-read the test file to pin the replacement.
_MATCH_MISMATCH_RE = re.compile(
    r"Expected regex:\s*'([^']*)'\s*\n\s*E?\s*Actual message:\s*'([^']*)'"
)

_FILE_RE = re.compile(r"\b([\w./-]+\.py)\b")

# The PRIOR_CODE marker only counts at COLUMN 0 (F4, merge-gate review):
# classify composes it on its own line at column 0, and every rendered
# read/wrote/ran body is two-space indented, so a marker-lookalike inside a
# client-read file body can never win the split — the same column-0
# discipline every block parser uses (fenced block grammar). ``\n`` after
# the marker is consumed here so prior_code keeps the write's own leading
# whitespace.
_PRIOR_CODE_SPLIT_RE = re.compile(r"(?m)^" + re.escape(_PRIOR_CODE_MARKER) + r"\n")

# A file block in the rendered context ([wrote ...] or [read ...]) — mirrors
# accept_gather.py's _FILE_HEADER_RE/_workspace: body lines carry a two-
# space indent the renderer added, so a header lookalike in untrusted
# content can never be mistaken for a real header (fenced block grammar).
# MAJOR 1 (review round 1, #145): '(over-budget)' (C1) joins the variant
# alternation alongside accept_gather.py's fix — a missing variant here
# doesn't materialize a phantom file (visible_test only accepts a
# test_*.py-shaped, non-variant name), but it silently mis-parses the
# header instead of correctly recognizing it as unavailable.
_FILE_HEADER_RE = re.compile(
    r"^assistant: \[(?:wrote|read) ([^\]]+?)"
    r"( \((?:truncated|failed|oversize|over-budget)\))?\]$"
)


def _raw_input(payload: dict[str, object]) -> str:
    for key in ("input_data", "input"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _split_dispatch_input(text: str) -> tuple[str, str, str]:
    """(conversation, prior_code, task) from classify's composed
    dispatch_input: cut at the request marker as every reader cuts it
    (``split_request``); the PRIOR_CODE_MARKER line in the text before it
    splits the prior code out from the conversation (mirrors accept_gather's
    HELD_TESTS_MARKER split). The prior code is embedded like all model
    text (B-B) and comes back byte for byte."""
    request = _split_request(text)
    if not request.marked:
        marker = _PRIOR_CODE_SPLIT_RE.search(text)
        if marker is None:
            return text, "", ""
        prior_code = _unembed_block(text[marker.end() :])
        return text[: marker.start()].strip(), prior_code, ""
    conversation, prior_code = request.context, ""
    marker = _PRIOR_CODE_SPLIT_RE.search(conversation)
    if marker:
        # the marker line (and its trailing newline) is consumed by the
        # regex; the rest is the write, embedded, up to the request marker
        prior_code = _unembed_block(conversation[marker.end() :])
        conversation = conversation[: marker.start()]
    return conversation.strip(), prior_code, request.requirement.strip()


def _visible_test(context: str) -> str:
    """The latest ``[read test_*.py]`` block's body — the visible test
    rung 1.5 read, when it fired. "" when none exists (rung 1.5 skipped, or
    the failure came from a wider client-run suite)."""
    lines = _column_lines(context)
    index = 0
    latest = ""
    while index < len(lines):
        header = _FILE_HEADER_RE.match(lines[index])
        index += 1
        if not header:
            continue
        body_lines: list[str] = []
        while index < len(lines):
            line = lines[index]
            if line.startswith("  "):
                body_lines.append(line[2:])
            elif not line.strip():
                body_lines.append("")
            else:
                break
            index += 1
        name = header.group(1).rsplit("/", 1)[-1]
        if not header.group(2) and name.startswith("test_") and name.endswith(".py"):
            latest = "\n".join(body_lines).strip()
    return latest


def _deterministic_edit(prior_code: str, failure_body: str) -> str:
    """The pinned string-literal replacement, or "" when the failure isn't
    the pinnable match-mismatch shape, or the actual value can't be
    unambiguously located in the source — fails CLOSED to the model edit
    (never guesses which occurrence to replace)."""
    match = _MATCH_MISMATCH_RE.search(failure_body)
    if not match:
        return ""
    expected, actual = match.group(1), match.group(2)
    if not actual or prior_code.count(actual) != 1:
        return ""
    return prior_code.replace(actual, expected, 1)


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    text = _raw_input(payload)
    conversation, prior_code, task = _split_dispatch_input(text)

    run = _latest_ran_block(conversation)
    failure_body = run[3] if run else ""
    visible_test = _visible_test(conversation)
    file_match = _FILE_RE.search(task)
    target_path = file_match.group(1) if file_match else ""
    target_file = target_path.rsplit("/", 1)[-1] if target_path else ""
    # #184 mechanism 4: the re-fix sandbox gets the same conversation
    # workspace the build routes already do — a candidate importing a
    # sibling module the conversation wrote (or the client read) this
    # session now loads, exactly as it does on the client. target_path is
    # the A1 root-resolution hint (rule b): a lone absolute header naming
    # THIS turn's own target recovers its real directory.
    entries, workspace_root_rule = _resolve_workspace_entries(conversation, target_path)
    workspace = _fold_workspace(entries)

    deterministic_code = _deterministic_edit(prior_code, failure_body)

    print(
        json.dumps(
            {
                "prior_code": prior_code,
                "failure_body": failure_body,
                "visible_test": visible_test,
                "target_file": target_file,
                "target_path": target_path,
                "workspace": workspace,
                "workspace_root_rule": workspace_root_rule,
                "task": task,
                "deterministic_code": deterministic_code,
                "needs_model_edit": not deterministic_code,
            }
        )
    )


if __name__ == "__main__":
    main()
