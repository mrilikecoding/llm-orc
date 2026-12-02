#!/usr/bin/env python3
"""run-command shape, select node: the task to a registry command.

Reads the turn's ask and emits ``{"ok": true, "command": <registry name>,
"args": {"paths": [...]}}``, or ``{"ok": false, "reason": ...}``. The reading
is ``_commands.read_ask``, the same one classify routes with: a pytest ask
runs what main ran, a ruff ask runs ``ruff check .``, and three cases are
refused by name (``ruff format``, two commands, a test file name the registry
refuses). No model call.
"""

# /// llm-orc
# files = ["_commands.py", "_helpers.py"]
# ///

from __future__ import annotations

import json
import sys
from typing import Any

from _commands import read_ask


def _task(raw: str) -> str:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(data, dict):
        return str(data)
    inner = data.get("input_data", data.get("input", ""))
    return inner if isinstance(inner, str) else json.dumps(inner)


def select(task: str) -> dict[str, Any]:
    """The command and arguments ``task`` asks for, or why it asks for none."""
    reading = read_ask(task)
    if not reading.command:
        return {"ok": False, "reason": "the ask does not name a command to run"}
    if reading.refusal:
        return {"ok": False, "reason": reading.refusal}
    return {
        "ok": True,
        "command": reading.command,
        "args": {"paths": reading.paths},
    }


def main() -> None:
    print(json.dumps(select(_task(sys.stdin.read().strip()))))


if __name__ == "__main__":
    main()
