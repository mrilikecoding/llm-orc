"""How an ask reads as a client command run (the run-command shape).

Shared by classify (does the turn ask for a run at all) and command_select
(which registry command): both call ``read_ask``, so the route and the
selection cannot read an ask differently. No model text ever builds a command.

The rules do the least that is safe. The word ``ruff`` picks ``ruff check .``
and no path is read from the ask; else pytest runs exactly what main ran
(``pytest -q`` plus the test files main named, see ``test_files_to_run``).
Refused by name: ``ruff format``, both ``ruff`` and ``pytest`` in one ask, and
a test file name the registry's ``render`` refuses. Everything else in the
ask is context.
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import re
from dataclasses import dataclass, field

from _helpers import named_test_files

from llm_orc.core.execution.effect_commands import EffectCommandError, render

_RUN_VERB = r"\b(?:re-?run|run|execute)\b"
_RUN_VERB_RE = re.compile(_RUN_VERB, re.IGNORECASE)

# Politeness that may precede the run verb of a ruff ask.
_LEAD = r"^\s*(?:(?:please|pls|kindly|ok|okay|now|just|then)\b[,\s]*)*"

# Main's run phrasing for pytest: a run verb then, within the same sentence
# fragment, the thing to run. A ruff ask has no main rule, so it must be led by
# the run verb: a question ("should I run ruff?") or a negation ("don't run
# ruff") is not an imperative and goes where main sent every ruff ask, to the
# decider.
_PYTEST_PHRASE_RE = re.compile(
    _RUN_VERB + r"[^.!?\n]{0,60}?\b(?:tests?|pytest|suite)\b", re.IGNORECASE
)
_RUFF_PHRASE_RE = re.compile(
    _LEAD + _RUN_VERB + r"[^.!?\n]{0,60}?\bruff\b", re.IGNORECASE
)
_RUFF_WORD_RE = re.compile(r"\bruff\b", re.IGNORECASE)
_PYTEST_WORD_RE = re.compile(r"\bpytest\b", re.IGNORECASE)
_RUFF_FORMAT_RE = re.compile(r"\bruff\s+format\b", re.IGNORECASE)

# Defense in depth on top of FILE_RE's charset, as on main.
_SAFE_ARG_RE = re.compile(r"^[\w./-]+$")


@dataclass
class Reading:
    """What an ask says: the registry command ('' when it is no run), the
    paths it names, or why it cannot be honored."""

    command: str = ""
    paths: list[str] = field(default_factory=list)
    refusal: str = ""


def test_files_to_run(task: str) -> list[str]:
    """The test files a pytest run of ``task`` names: main's rule, which the
    fix chain's ``need-run`` command uses too."""
    return [path for path in named_test_files(task) if _SAFE_ARG_RE.match(path)]


def _is_run_ask(task: str) -> bool:
    """Main's run phrasings (a run verb, then tests, pytest or suite within a
    fragment; or a run verb with a named test file), or a run verb leading a
    ruff ask."""
    return bool(
        _PYTEST_PHRASE_RE.search(task)
        or (_RUN_VERB_RE.search(task) and named_test_files(task))
        or _RUFF_PHRASE_RE.search(task)
    )


def _bad_path(paths: list[str]) -> str:
    """The reason the registry refuses ``paths``, naming the first bad one."""
    for path in paths:
        try:
            render("pytest", {"paths": [path]})
        except EffectCommandError:
            return f'"{path}" is not a test file name this serve runs'
    try:
        render("pytest", {"paths": paths})
    except EffectCommandError as error:
        return str(error)
    return ""


def read_ask(task: str) -> Reading:
    """The one reading of an ask, for the route and for the selection."""
    if not _is_run_ask(task):
        return Reading()
    if _RUFF_WORD_RE.search(task):
        if _PYTEST_WORD_RE.search(task):
            return Reading(
                command="both",
                refusal="the ask names more than one command (pytest and "
                "ruff); one command at a time",
            )
        asked = _RUFF_FORMAT_RE.search(task)
        if asked:
            return Reading(
                command="ruff_check",
                refusal=f'the ask says "{asked.group(0)}"; this serve runs '
                "`ruff check` only",
            )
        return Reading("ruff_check")
    paths = test_files_to_run(task)
    return Reading("pytest", paths, _bad_path(paths))
