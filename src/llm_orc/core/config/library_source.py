"""Where the library is: one rule for the library commands, the MCP library
tools and first-start setup."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parents[2]
_FOLDER = "llm-orchestra-library"


def find_library(checkout: Path) -> Path | None:
    """The library's folder, or None. ``checkout`` is the folder that may hold
    an ``llm-orchestra-library/``."""
    return next(
        (path for _, path, refusal in _candidates(checkout) if refusal is None), None
    )


def no_library_message(checkout: Path) -> str:
    """What :func:`find_library` looked at, why none counted, and what to do."""
    lines = ["No library found. Looked at:"]
    lines += [f"  {place}: {refusal}" for place, _, refusal in _candidates(checkout)]
    if os.environ.get("LLM_ORC_LIBRARY_SOURCE") == "remote":
        lines.append(
            "LLM_ORC_LIBRARY_SOURCE=remote is ignored: the library is read "
            "from this machine only."
        )
    lines.append(
        "Clone https://github.com/mrilikecoding/llm-orchestra-library and set "
        "LLM_ORC_LIBRARY_PATH to it."
    )
    return "\n".join(lines)


def _candidates(checkout: Path) -> Iterator[tuple[str, Path, str | None]]:
    """Each place in order: its label, its path, and why it does not count."""
    named = os.environ.get("LLM_ORC_LIBRARY_PATH")
    if named:
        # A folder the user names is trusted as it is: it may hold only
        # profiles or templates.
        refusal = None if Path(named).is_dir() else "not a directory"
        yield f"LLM_ORC_LIBRARY_PATH={named}", Path(named), refusal
    else:
        yield "LLM_ORC_LIBRARY_PATH", Path(), "not set"

    # The second is the copy beside llm-orc's own source.
    for folder in (checkout, _PACKAGE_DIR.parent.parent):
        library = folder / _FOLDER
        yield str(library), library, _why_not_a_library(library)


def _why_not_a_library(library: Path) -> str | None:
    # An empty folder does not count: a clone without its submodules leaves
    # one, and it would hide a real library elsewhere.
    if not library.is_dir():
        return "no such folder"
    ensembles = library / "ensembles"
    if not ensembles.is_dir():
        return "no ensembles/ directory"
    if not any(ensembles.iterdir()):
        return "ensembles/ is empty"
    return None
