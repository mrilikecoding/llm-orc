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

from llm_orc.web.serving.chunks import ClientToolCall, ContentDelta, OrchestratorChunk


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


def with_preamble(
    chunks: list[OrchestratorChunk], preamble: object
) -> list[OrchestratorChunk]:
    """``chunks`` with the outcome's one-sentence ``preamble`` ahead of the
    write call, in the same assistant message. What the file leaves out is
    true whether or not the client applies the write. A refusal (no call
    first) never carries it."""
    if isinstance(preamble, str) and preamble and isinstance(chunks[0], ClientToolCall):
        return [ContentDelta(content=preamble), *chunks]
    return chunks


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


# A write block the selected cap cannot afford keeps its header, marked with
# the existing bodyless variant every reader already treats as "this file
# exists and its content is not in view" (#84). When even the headers run
# out, this one line says the rendering was cut, so no reader concludes from
# silence that a file does not exist. accept_gather mirrors the line.
OVER_BUDGET_SUFFIX = " (over-budget)]"
RENDER_CUT_LINE = "assistant: [more files not shown]"


def _marked_header(block: str) -> str:
    """The bodyless ``(over-budget)`` header for a ``[wrote ...]`` block."""
    header = block.splitlines()[0].removesuffix(" (truncated)]").removesuffix("]")
    return header + OVER_BUDGET_SUFFIX


def fit_write_blocks(blocks: Sequence[str], cap: int, header_cap: int) -> list[str]:
    """Whole blocks up to ``cap`` characters, in the given order (most
    relevant first); never a block cut mid-body. From the first block that
    does not fit, every later block leaves only its marked header, up to
    ``header_cap`` characters of headers; the rest, the least relevant,
    leave the one ``RENDER_CUT_LINE``."""
    kept: list[str] = []
    size = 0
    for block in blocks:
        cost = len(block) + (1 if kept else 0)
        if size + cost > cap:
            break
        kept.append(block)
        size += cost
    spent = 0
    for block in blocks[len(kept) :]:
        header = _marked_header(block)
        if spent + len(header) + 1 > header_cap:
            return [*kept, RENDER_CUT_LINE]
        kept.append(header)
        spent += len(header) + 1
    return kept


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
