#!/usr/bin/env python3
"""run-command shape, select node: the task to a registry command.

Reads the turn's ask and emits ``{"ok": true, "command": <registry name>,
"args": {"paths": [...]}}``, or ``{"ok": false, "reason": ...}``. The reading
is ``_commands.read_ask``, the same one classify routes with: a pytest ask
runs what main ran, a ruff ask starts as ``ruff check .``, and three cases are
refused by name (``ruff format``, two commands, a test file name the registry
refuses). No model call here.

``ask_targets`` is true only for a ruff ask that is not refused: it guards the
shape's targets seat, which reads ``ask`` (the ask text) and proposes paths for
the resolve node to check. Every other ask never reaches a model.
"""

# /// llm-orc
# files = ["_commands.py", "_helpers.py"]
# ///

from __future__ import annotations

import json
import re
import sys
from typing import Any

from _commands import _PYTEST_PHRASE_RE, read_ask


def _task(raw: str) -> str:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(data, dict):
        return str(data)
    inner = data.get("input_data", data.get("input", ""))
    return inner if isinstance(inner, str) else json.dumps(inner)


# Words that say a path is left out. No check can tell which path an exclusion
# means: a proposal of the excluded path is a token of the ask and a valid path.
# "but not" is covered by "not".
_EXCLUDING_RE = re.compile(
    r"\b(?:except|excluding|exclude|without|not|skip|ignore)\b", re.IGNORECASE
)


def _abstains(task: str) -> bool:
    """True when a ruff ask runs the whole project without asking the seat.

    Abstains, never narrows. A word the user typed can name a path and mean
    something else: "run the tests and ruff" says tests as the other command,
    and "everything except tests/" names the path it leaves out. Nothing
    after the seat can tell, so the ask goes to the whole project, today's
    command. The first cause is the pytest phrasing ``_commands`` already
    reads; the second is a closed list of exclusion words.
    """
    return bool(_PYTEST_PHRASE_RE.search(task) or _EXCLUDING_RE.search(task))


def select(task: str) -> dict[str, Any]:
    """The command and arguments ``task`` asks for, or why it asks for none."""
    reading = read_ask(task)
    if not reading.command:
        return {"ok": False, "reason": "the ask does not name a command to run"}
    if reading.refusal:
        return {"ok": False, "reason": reading.refusal, "ask_targets": False}
    selected: dict[str, Any] = {
        "ok": True,
        "command": reading.command,
        "args": {"paths": reading.paths},
        "ask_targets": reading.command == "ruff_check" and not _abstains(task),
    }
    if selected["ask_targets"]:
        selected["ask"] = task
    return selected


def main() -> None:
    print(json.dumps(select(_task(sys.stdin.read().strip()))))


if __name__ == "__main__":
    main()
