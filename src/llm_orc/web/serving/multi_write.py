"""Several files in one build turn (#123).

A multi-file outcome arrives as ``{"finish": False, "writes": [{file,
content}, ...]}`` with no top-level ``file``/``content``, code first. The
caller sends one write tool call per entry in one assistant message; later
turns read every CONFIRMED write of such a message back from history.

Kept out of ``serving_ensemble_caller`` for the same reason as
``write_confirmation``: that file sits at the session token budget, so new
logic lives here and the caller only wires it in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def outcome_writes(outcome: dict[str, Any]) -> list[tuple[Any, Any]] | None:
    """(path, content) of every file the outcome asks to write, in order,
    or ``None`` when it asks for no write.

    The RAW values are returned so the caller's empty-deliverable guard can
    tell an empty file from a malformed one. A ``writes`` entry that is not
    a dict yields ``(None, None)``: malformed, never skipped, so one bad
    entry refuses the turn instead of shrinking it."""
    writes = outcome.get("writes")
    if isinstance(writes, list) and writes:
        return [
            (entry.get("file"), entry.get("content"))
            if isinstance(entry, dict)
            else (None, None)
            for entry in writes
        ]
    if "file" in outcome and "content" in outcome:
        return [(outcome["file"], outcome["content"])]
    return None


def render_write_blocks(
    writes: Sequence[dict[str, Any]],
    file_cap: int,
    indent: Callable[[str], str],
) -> list[str]:
    """One ``assistant: [wrote <path>]`` block per confirmed write, in call
    order. A body over ``file_cap`` is cut and marked ``(truncated)`` so
    gather never materializes a corrupted file."""
    blocks: list[str] = []
    for arguments in writes:
        body = str(arguments.get("content", ""))
        path = arguments["filePath"]
        if len(body) > file_cap:
            header = f"assistant: [wrote {path} (truncated)]"
            blocks.append(f"{header}\n{indent(body[:file_cap])}")
        else:
            blocks.append(f"assistant: [wrote {path}]\n{indent(body)}")
    return blocks


def path_fields(paths: Sequence[str]) -> dict[str, Any]:
    """The ledger fields for an ask's confirmed paths: ``path`` is the first
    (what every existing reader takes), ``paths`` the full list, present
    only when the ask wrote more than one file."""
    fields: dict[str, Any] = {}
    if paths:
        fields["path"] = paths[0]
    if len(paths) > 1:
        fields["paths"] = list(paths)
    return fields
