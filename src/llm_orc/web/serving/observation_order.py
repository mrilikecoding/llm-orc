"""For one path, the latest observation of its content wins (#123).

The serve sees a file's content two ways: a write it made (confirmed by the
client's own result) and a read the client answered. Both end up as blocks in
the rendered context, and a later block of a path replaces an earlier one. A
confirmed write used to hide every read of its path whatever the order, so a
file the user edited after the serve wrote it was seen through the stale
write. Order is the position of the tool call in the conversation (message,
then call within the message), never rendered text.

A path has several spellings: the serve writes the one the ask uses
(``todo/storage.py``) while a client reads the absolute one a glob returned
(``/w/todo/storage.py``). ``same_file`` is the one definition of "the same
file" for two spellings: an absolute and a relative path are one file only
when the absolute one is exactly the workspace root plus the relative one,
and with no resolvable root nothing is known, so they are not. Superseding
the wrong file is worse than keeping a stale view.

Kept out of ``serving_ensemble_caller`` for the same reason as
``multi_write``: that file sits at its size budget.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Iterable, Sequence
from typing import Any

# The client tools the serve itself reads with; any other tool name is not a
# read here. The caller imports this as its ``_READ_TOOL_CANDIDATES``.
READ_TOOL_CANDIDATES = ("read", "read_file", "Read")
_READ_TOOLS = frozenset(READ_TOOL_CANDIDATES)
# An argument that makes a call a write or an edit, never a read.
_NOT_A_READ = ("content", "oldString", "newString")


def is_read_arguments(arguments: dict[str, Any]) -> bool:
    """A read tool call's arguments: a filePath and nothing that writes or
    edits. An ``edit`` call (``oldString``/``newString``) answers "Edit
    applied", which is a status line, not the file."""
    return bool(arguments.get("filePath")) and not any(
        key in arguments for key in _NOT_A_READ
    )


def _plain(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return path


_GLOB_HEADER_RE = re.compile(
    r"^assistant: \[globbed [^\]]+?( \((?:truncated|failed)\))?\]$"
)


def listing_root(rendered_globs: str) -> str:
    """The workspace root a listing shows: the longest common directory of
    the LATEST usable ``[globbed ...]`` block, when at least two of its paths
    are absolute, else ``""``. Mirrors the gate's ``_helpers._glob_listing_
    root`` (a drift test runs both), except that a truncated listing gives no
    root: its paths are a sample and their common directory can be deeper
    than the real root."""
    lines = rendered_globs.splitlines()
    paths: list[str] = []
    truncated = False
    index = 0
    while index < len(lines):
        header = _GLOB_HEADER_RE.match(lines[index])
        index += 1
        if not header:
            continue
        body: list[str] = []
        while index < len(lines) and lines[index].startswith("  "):
            body.append(lines[index][2:])
            index += 1
        if header.group(1) != " (failed)":
            paths, truncated = body, header.group(1) == " (truncated)"
    absolute = [path for path in paths if path.startswith("/")]
    if truncated or len(absolute) < 2:
        return ""
    root = posixpath.commonpath(absolute)
    return root if root not in ("", "/") else ""


def workspace_root(messages: Sequence[Any]) -> str:
    """The root, from this turn's answered glob listing; ``""`` when there
    is none or it settles nothing. Imported late: the caller owns the glob
    rendering and imports this module."""
    from llm_orc.web.serving.serving_ensemble_caller import (
        _glob_blocks,
        _latest_user_index,
    )

    items = list(messages)
    return listing_root("\n".join(_glob_blocks(items[_latest_user_index(items) + 1 :])))


def same_file(first: str, second: str, root: str = "") -> bool:
    """Two spellings of one file: equal after dropping a leading ``./``, or
    one absolute and the other relative with the absolute exactly
    ``root`` + ``/`` + the relative. With no ``root`` an absolute and a
    relative path are not known to be one file. Never by suffix or basename,
    never case-folded."""
    one, two = _plain(first), _plain(second)
    if one == two:
        return True
    if not root or one.startswith("/") == two.startswith("/"):
        return False
    absolute, relative = (one, two) if one.startswith("/") else (two, one)
    return absolute == f"{root}/{relative}"


def owners(read_path: str, written: Iterable[str], root: str = "") -> set[str]:
    """The written paths a read of ``read_path`` is of."""
    return {path for path in written if same_file(read_path, path, root)}


def _calls(messages: Sequence[Any]) -> list[tuple[tuple[int, int], dict[str, Any]]]:
    """(position, call) of every tool call: message index, then the call's
    index within the message."""
    return [
        ((index, order), call)
        for index, message in enumerate(messages)
        for order, call in enumerate(getattr(message, "tool_calls", ()) or ())
        if isinstance(call, dict)
    ]


def _arguments(call: dict[str, Any]) -> dict[str, Any] | None:
    function = call.get("function", {})
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None
    return arguments if isinstance(arguments, dict) else None


def _answers(messages: Sequence[Any]) -> dict[str, str]:
    return {
        str(message.tool_call_id): str(getattr(message, "content", None) or "")
        for message in messages
        if getattr(message, "tool_call_id", None)
    }


def _failed_read(path: str, result: str) -> bool:
    """A read that came back as an error, a missing file or nothing: the
    caller's own notion of ``[read <path> (failed)]``, not a view of the
    file. A truncated or oversize read is still a view, marked as it is."""
    from llm_orc.web.serving.serving_ensemble_caller import _render_read_block

    block, _ = _render_read_block(path, result)
    return block.startswith(f"assistant: [read {path} (failed)]")


def _writes(
    messages: Sequence[Any], confirmed: frozenset[str]
) -> list[tuple[tuple[int, int], str, str]]:
    """(position, call id, path) of every confirmed write."""
    found = []
    for position, call in _calls(messages):
        arguments = _arguments(call)
        call_id = str(call.get("id") or "")
        if (
            arguments
            and arguments.get("filePath")
            and "content" in arguments
            and call_id in confirmed
        ):
            found.append((position, call_id, str(arguments["filePath"])))
    return found


def _reads(messages: Sequence[Any]) -> list[tuple[tuple[int, int], str]]:
    """(position, path) of every read the client answered and that worked: a
    read tool the serve itself would call, no edit-shaped arguments, and a
    tool result for its id that is not a failure."""
    answers = _answers(messages)
    found = []
    for position, call in _calls(messages):
        arguments = _arguments(call)
        function = call.get("function", {})
        if (
            arguments
            and is_read_arguments(arguments)
            and function.get("name") in _READ_TOOLS
            and str(call.get("id") or "") in answers
            and not _failed_read(
                str(arguments["filePath"]), answers[str(call.get("id") or "")]
            )
        ):
            found.append((position, str(arguments["filePath"])))
    return found


def live_write_ids(
    messages: Sequence[Any], confirmed: frozenset[str]
) -> frozenset[str]:
    """The confirmed write ids whose content is still the latest observation:
    a write followed, later in the conversation, by an answered read of the
    same file is superseded by that read, so it drops out and the read
    renders as the read it is (with its own truncation or oversize marking).
    An edit by some other model leaves the write as the view."""
    writes = _writes(messages, confirmed)
    paths = {path for _, _, path in writes}
    root = workspace_root(messages)
    stale: set[str] = set()
    for read_position, read_path in _reads(messages):
        owned = owners(read_path, paths, root)
        stale |= {
            call_id
            for position, call_id, path in writes
            if path in owned and position < read_position
        }
    return confirmed - stale


def read_is_covered(
    read_path: str,
    live_paths: set[str],
    messages: Sequence[Any],
    confirmed: frozenset[str],
) -> bool:
    """Whether a live written block already stands for this read's file, so
    the context holds one block for it."""
    written = {path for _, _, path in _writes(messages, confirmed)}
    root = workspace_root(messages)
    return bool(owners(read_path, written, root) & live_paths)


def superseded_reads(messages: Sequence[Any]) -> frozenset[str]:
    """Read paths a later read of the same file (another spelling) replaces,
    so the context holds one read block per file. With no known root two
    spellings are two files and both stay."""
    root = workspace_root(messages)
    last: dict[str, tuple[int, int]] = {}
    for position, path in _reads(messages):
        last[path] = max(position, last.get(path, position))
    return frozenset(
        path
        for path, position in last.items()
        if any(
            other != path and same_file(path, other, root) and later > position
            for other, later in last.items()
        )
    )
