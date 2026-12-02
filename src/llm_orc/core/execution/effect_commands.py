"""The closed registry of commands a client effect may ask the client to run.

A model never supplies command text. A ``client: run`` node names an entry
here and passes typed parameters; ``render`` builds the command line from the
entry's template. There is one parameter type, a list of relative paths, and
each path must be made of a short ASCII alphabet with no shell or option
meaning: the rule is ``_PATH`` below. Adding a command is a reviewed code
change, since each template runs on the user's machine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

#: Longest list and longest single path a command accepts.
MAX_PATHS = 50
MAX_PATH_LENGTH = 200

#: One relative path: segments of ``[A-Za-z0-9_.-]`` joined by ``/``. A segment
#: may not start with ``-`` (so no option can follow a separator), and the
#: segment ``..`` is excluded. A leading ``/`` or ``~`` is outside the alphabet.
_SEGMENT = r"(?!-)(?!\.\.(?:/|$))[A-Za-z0-9_.\-]+"
_PATH = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})*", re.ASCII)


class EffectCommandError(ValueError):
    """The command or its parameters are not acceptable."""


@dataclass(frozen=True)
class EffectCommand:
    """A command template: ``prefix`` then the paths, or ``default_paths``."""

    prefix: str
    default_paths: tuple[str, ...] = ()


COMMANDS: dict[str, EffectCommand] = {
    "pytest": EffectCommand("pytest -q"),
    "ruff_check": EffectCommand("ruff check", default_paths=(".",)),
}


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _validated_paths(command: str, value: Any) -> list[str]:
    if not isinstance(value, list):
        raise EffectCommandError(
            f"command {command!r}: paths must be a list, got {_shown(value)}"
        )
    if len(value) > MAX_PATHS:
        raise EffectCommandError(
            f"command {command!r}: paths takes at most {MAX_PATHS} entries"
        )
    for index, path in enumerate(value):
        if not isinstance(path, str) or len(path) > MAX_PATH_LENGTH:
            raise EffectCommandError(
                f"command {command!r}: paths[{index}] must be a string of "
                f"at most {MAX_PATH_LENGTH} characters, got {_shown(path)}"
            )
        if not _PATH.fullmatch(path):
            raise EffectCommandError(
                f"command {command!r}: paths[{index}] {_shown(path)} is not a "
                "relative path of letters, digits, '_', '.', '-' and '/' (no "
                "'..', no leading '/' or '-' in any segment)"
            )
    return list(value)


def render(name: str, params: dict[str, Any]) -> str:
    """The command line for ``name`` with ``params``, or an error saying why not."""
    command = COMMANDS.get(name) if isinstance(name, str) else None
    if command is None:
        raise EffectCommandError(
            f"unknown command {_shown(name)}; known: {', '.join(sorted(COMMANDS))}"
        )
    if not isinstance(params, dict):
        raise EffectCommandError(
            f"command {name!r}: params must be a mapping, got {_shown(params)}"
        )
    unknown = sorted(set(params) - {"paths"})
    if unknown:
        raise EffectCommandError(
            f"command {name!r}: unknown parameter {_shown(unknown[0])}"
        )
    paths = _validated_paths(name, params.get("paths", []))
    return " ".join([command.prefix, *(paths or command.default_paths)])
