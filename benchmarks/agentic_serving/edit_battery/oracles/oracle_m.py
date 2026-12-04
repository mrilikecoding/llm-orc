"""Ask m: a "Commands" section in README.md, one backticked bullet per command.

Reading taken from the ask. The CLI has two commands, add and list. The bullets
under the heading must name exactly those: a missing command fails, and so does
an extra one, because a README that lists a command the tool does not have is
wrong documentation. Heading: any ATX level (``#`` to ``######``) or a setext
heading, text "Commands". The section runs to the next heading of the same or a
higher level. Bullets: ``-``, ``*`` or ``+``, then a backticked name first.
A bullet for an option such as ``--store`` is allowed. No workspace Python
is imported.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_COMMANDS = {"add", "list"}
_ORIGINAL = [
    "# todo-cli",
    "A small JSON-backed todo list with a command-line interface.",
    "- `todo/storage.py` — `TodoStore`: add, list, complete",
    "- `todo/cli.py` — `todo add <text>`, `todo list`",
]
_ATX = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t#]*$")
_SETEXT = re.compile(r"^(=+|-{2,})[ \t]*$")
_BULLET = re.compile(r"^[ \t]*[-*+][ \t]+`([^`]+)`")


def _lines() -> list[str]:
    return (_ROOT / "README.md").read_text(encoding="utf-8").splitlines()


def _headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line index, level, text) for every heading."""
    found: list[tuple[int, int, str]] = []
    for i, line in enumerate(lines):
        atx = _ATX.match(line)
        if atx:
            found.append((i, len(atx.group(1)), atx.group(2).strip()))
        elif i > 0 and lines[i - 1].strip() and _SETEXT.match(line):
            level = 1 if line.startswith("=") else 2
            found.append((i - 1, level, lines[i - 1].strip()))
    return found


def _section() -> list[str] | None:
    lines = _lines()
    heads = _headings(lines)
    for pos, (index, level, text) in enumerate(heads):
        if text.strip("`*_ ").lower() != "commands":
            continue
        start = index + (2 if not lines[index].lstrip().startswith("#") else 1)
        end = len(lines)
        for later in heads[pos + 1 :]:
            if later[1] <= level:
                end = later[0]
                break
        return lines[start:end]
    return None


def test_a_commands_heading_exists() -> None:
    assert _section() is not None


def test_bullets_name_exactly_the_cli_commands() -> None:
    section = _section()
    assert section is not None
    names = [m.group(1) for line in section if (m := _BULLET.match(line))]
    # A bullet for an option (a name starting with "-", such as --store) is not
    # a command and is allowed: the ask says to list each command, not only
    # commands. A name that is neither a command nor an option fails.
    commands = [n for n in names if not n.startswith("-")]
    assert sorted(commands) == sorted(_COMMANDS)


def test_the_original_readme_text_is_still_there() -> None:
    lines = [line.rstrip() for line in _lines()]
    for original in _ORIGINAL:
        assert original in lines, original


def test_only_the_readme_changed() -> None:
    assert json.loads(os.environ["EDIT_CHANGED"]) == ["README.md"]
