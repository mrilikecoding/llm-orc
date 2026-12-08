"""The closed registry of commands a client effect may ask the client to run.

A model never supplies command text. A ``client: run`` node names an entry
here and passes typed parameters; ``render`` builds the command line from the
entry's template. There is one parameter type, a list of relative paths, and
each path must be made of a short ASCII alphabet with no shell or option
meaning: the rule is ``_PATH`` below. Adding a command is a reviewed code
change, since each template runs on the user's machine.

``overlay_pytest`` is the one command with a program of its own: it runs the
project's tests on a copy of the tree with a bundle of candidate files laid
over it, so the candidate never lands in the working tree. The bundle reaches
the client through a ``client: write`` node, never through a shell.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from llm_orc.core.execution.overlay_program import OVERLAY_PROGRAM as OVERLAY_PROGRAM

#: Longest list and longest single path a command accepts.
MAX_PATHS = 50
MAX_PATH_LENGTH = 200

#: One relative path: segments of ``[A-Za-z0-9_.-]`` joined by ``/``. A segment
#: may not start with ``-`` (so no option can follow a separator), and the
#: segment ``..`` is excluded. A leading ``/`` or ``~`` is outside the alphabet.
_SEGMENT = r"(?!-)(?!\.\.(?:/|$))[A-Za-z0-9_.\-]+"
_PATH = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})*", re.ASCII)


#: The one place a ``client: write`` may put a file: a bundle named for the
#: SHA-256 of its content, under the scratch root.
SCRATCH_ROOT = ".llm-orc-scratch"
MAX_WRITE_CHARACTERS = 1_000_000
_BUNDLE_PATH = re.compile(rf"{re.escape(SCRATCH_ROOT)}/([0-9a-f]{{64}})\.bundle")

_OVERLAY_EXIT = re.compile(r"overlay exit=(\d{1,3}) bundle=([0-9a-f]{64})", re.ASCII)
_OVERLAY_FILES = re.compile(r"overlay files replaced=(\d+) created=(\d+)", re.ASCII)


class EffectCommandError(ValueError):
    """The command or its parameters are not acceptable."""


@dataclass(frozen=True)
class EffectCommand:
    """A command template: ``prefix`` then the paths, or ``default_paths``.

    With ``bundle_first`` the first path is required and must be a scratch
    bundle; the rest are test paths as for any other command.
    """

    prefix: str
    default_paths: tuple[str, ...] = ()
    bundle_first: bool = False


COMMANDS: dict[str, EffectCommand] = {
    "pytest": EffectCommand("pytest -q"),
    "ruff_check": EffectCommand("ruff check", default_paths=(".",)),
    "overlay_pytest": EffectCommand(
        f"python3 -I -c '{OVERLAY_PROGRAM}'", bundle_first=True
    ),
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


def is_bundle_path(path: Any) -> bool:
    """Whether ``path`` is ``SCRATCH_ROOT/<64 lowercase hex>.bundle``."""
    return isinstance(path, str) and _BUNDLE_PATH.fullmatch(path) is not None


def _check_bundle_first(command: str, paths: list[str]) -> None:
    if not paths or not is_bundle_path(paths[0]):
        raise EffectCommandError(
            f"command {command!r}: paths[0] must be a scratch bundle, "
            f"{SCRATCH_ROOT}/<64 lowercase hex characters>.bundle"
        )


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
    if command.bundle_first:
        _check_bundle_first(name, paths)
    return " ".join([command.prefix, *(paths or command.default_paths)])


def write_digest(path: Any, content: Any) -> str:
    """The SHA-256 of ``content`` once ``path`` and ``content`` are acceptable
    for a ``client: write``: the path is ``SCRATCH_ROOT/<64 hex>.bundle``, the
    hex is the digest of the content's UTF-8 bytes, and the content is a
    string of at most ``MAX_WRITE_CHARACTERS`` characters."""
    match = _BUNDLE_PATH.fullmatch(path) if isinstance(path, str) else None
    if match is None:
        raise EffectCommandError(
            f"write path {_shown(path)} must be {SCRATCH_ROOT}/<64 lowercase "
            "hex characters>.bundle"
        )
    if not isinstance(content, str) or len(content) > MAX_WRITE_CHARACTERS:
        raise EffectCommandError(
            f"write content must be a string of at most {MAX_WRITE_CHARACTERS} "
            "characters"
        )
    try:
        digest = hashlib.sha256(content.encode()).hexdigest()
    except UnicodeEncodeError as exc:
        raise EffectCommandError("write content is not valid UTF-8 text") from exc
    if digest != match.group(1):
        raise EffectCommandError(
            f"write path {path!r} does not carry the digest of the content ({digest})"
        )
    return digest


@dataclass(frozen=True)
class OverlayResult:
    """What an ``overlay_pytest`` output says about itself."""

    exit: int
    stem: str
    replaced: int
    created: int


def overlay_result(output: str) -> OverlayResult | None:
    """The result an ``overlay_pytest`` output ends with, or None when its last
    two non-empty lines are not exactly ``overlay files replaced=<n>
    created=<m>`` and ``overlay exit=<n> bundle=<64 hex>``. Anything unreadable
    is None, never a pass. Whether a bundle that replaced nothing, or that
    edited tests, deserves trust is for the ensemble to judge."""
    lines = [line.removesuffix("\r") for line in output.split("\n") if line.strip()]
    if len(lines) < 2:
        return None
    files = _OVERLAY_FILES.fullmatch(lines[-2])
    done = _OVERLAY_EXIT.fullmatch(lines[-1])
    if files is None or done is None:
        return None
    return OverlayResult(
        int(done.group(1)),
        done.group(2),
        int(files.group(1)),
        int(files.group(2)),
    )
