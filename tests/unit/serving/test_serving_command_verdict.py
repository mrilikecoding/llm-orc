"""The run-command shape's verdict node: the client's answer to a reply.

The pytest outputs are recorded: the failing run is the "run the tests" turn
of a live ladder (2026-11-30), the passing one is the probe's "Run the tests"
ask. The ruff outputs are HAND-WRITTEN from ruff's documented formats (the
concise format, the full format, and the full format of ruff 0.12 and later,
which leads with the code and puts the location on an arrow line); none was
recorded from a run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llm_orc.web.serving.serving_ensemble_caller import _render_run_block

SCRIPTS = Path(__file__).resolve().parents[3] / ".llm-orc" / "scripts"
VERDICT = SCRIPTS / "agentic_serving" / "command_verdict.py"
RUN_VERDICT = SCRIPTS / "agentic_serving" / "run_verdict.py"

PYTEST_FAILING = (
    ".F........                                                               [100%]\n"
    "=================================== FAILURES ===================================\n"
    "___________________________ test_scale_empty_raises ____________________________\n"
    "\n"
    "    def test_scale_empty_raises():\n"
    '>       with pytest.raises(ValueError, match="no values"):\n'
    "             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
    "E       Failed: DID NOT RAISE <class 'ValueError'>\n"
    "\n"
    "test_buggy.py:11: Failed\n"
    "=========================== short test summary info ============================\n"
    "FAILED test_buggy.py::test_scale_empty_raises - Failed: DID NOT RAISE <class ...\n"
    "1 failed, 9 passed in 0.02s\n"
)
PYTEST_PASSING = (
    "...                                                                      [100%]\n"
    "3 passed in 0.01s\n"
)

RUFF_CLEAN = "All checks passed!\n"
RUFF_CONCISE = (
    "add.py:1:8: F401 [*] `os` imported but unused\n"
    "add.py:4:1: E302 Expected 2 blank lines, found 1\n"
    "Found 2 errors.\n"
    "[*] 1 fixable with the `--fix` option.\n"
)
RUFF_ARROW = (
    "F401 [*] `os` imported but unused\n"
    " --> add.py:1:8\n"
    "  |\n"
    "1 | import os\n"
    "  |        ^^\n"
    "  |\n"
    "help: Remove unused import: `os`\n"
    "\n"
    "Found 1 error.\n"
    "[*] 1 fixable with the `--fix` option.\n"
)


def _run_script(script: Path, payload: dict[str, Any]) -> Any:
    out = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["primary"]


def _verdict(
    command: str,
    output: str | None,
    *,
    path: str = "pytest",
    args: dict[str, Any] | None = None,
    rendered: str = "pytest -q",
    run_error: str | None = None,
) -> str:
    select = {"ok": True, "command": command, "args": args or {"paths": []}}
    done = {"done": True, "command": rendered, "output": output}
    run: dict[str, Any] = {"status": "success", "response": json.dumps(done)}
    if run_error is not None:
        run = {"status": "failed", "response": None, "error": run_error}
    deps = {"select": {"response": json.dumps(select)}, "run": run}
    primary: str = _run_script(VERDICT, {"input_data": "x", "dependencies": deps})
    return primary


def _legacy(command: str, output: str) -> str:
    block = _render_run_block(command, output)
    primary: str = _run_script(RUN_VERDICT, {"input": block})
    return primary


@pytest.mark.parametrize(
    "output", [PYTEST_FAILING, PYTEST_PASSING, "", "   \n", "x\n" * 4000]
)
def test_the_pytest_reply_is_the_one_run_verdict_gave(output: str) -> None:
    assert _verdict("pytest", output) == _legacy("pytest -q", output)


def test_the_recorded_failing_run_reads_as_it_did_live() -> None:
    assert _verdict("pytest", PYTEST_FAILING) == (
        "Ran `pytest -q`: 1 failed, 9 passed.\n"
        "FAILED test_buggy.py::test_scale_empty_raises - Failed: DID NOT RAISE "
        "<class ..."
    )


def test_the_recorded_passing_run_reads_as_it_did_live() -> None:
    assert _verdict("pytest", PYTEST_PASSING) == "Ran `pytest -q`: 3 passed."


def test_named_test_files_stay_in_the_command_the_reply_quotes() -> None:
    reply = _verdict("pytest", PYTEST_PASSING, rendered="pytest -q test_a.py")
    assert reply == "Ran `pytest -q test_a.py`: 3 passed."


def test_an_empty_pytest_output_is_called_empty() -> None:
    assert _verdict("pytest", "") == (
        "The test run could not execute: empty run result"
    )


def test_a_refused_permission_is_said_so() -> None:
    reply = _verdict("pytest", "The user rejected permission to use this tool")
    assert reply == "The test run was not permitted by the client (`pytest -q`)."


def test_a_clean_ruff_run() -> None:
    reply = _verdict("ruff_check", RUFF_CLEAN, rendered="ruff check .")
    assert reply == "Ran `ruff check .` (the whole project): all checks passed."


def test_ruff_findings_are_counted_and_listed() -> None:
    reply = _verdict("ruff_check", RUFF_CONCISE, rendered="ruff check .")
    assert reply == (
        "Ran `ruff check .` (the whole project): found 2 errors.\n"
        "add.py:1:8: F401 [*] `os` imported but unused\n"
        "add.py:4:1: E302 Expected 2 blank lines, found 1"
    )


_RUFF_SAID = "Ran `ruff check .` (the whole project), but could not read a ruff summary"


def _ruff(output: str) -> str:
    return _verdict("ruff_check", output, rendered="ruff check .")


def test_a_pass_phrase_quoted_in_a_finding_is_not_a_pass() -> None:
    """Real ruff on a file with ``import os`` and ``msg = "All checks
    passed!"`` quotes the line in its source context."""
    output = (
        "F401 [*] `os` imported but unused\n"
        " --> a.py:1:8\n"
        "  |\n"
        "1 | import os\n"
        "  |        ^^\n"
        '2 | msg = "All checks passed!"\n'
        "  |\n"
        "\n"
        "Found 1 error.\n"
    )
    assert _ruff(output).startswith(
        "Ran `ruff check .` (the whole project): found 1 error."
    )


def test_a_found_summary_wins_over_a_later_pass_line() -> None:
    reply = _ruff(
        "a.py:1:8: F401 `os` imported but unused\nFound 1 error.\n" + RUFF_CLEAN
    )
    assert reply.startswith("Ran `ruff check .` (the whole project): found 1 error.")


@pytest.mark.parametrize(
    "output",
    [
        'Traceback (most recent call last):\n  File "x", line 1\nOSError\n'
        + RUFF_CLEAN,
        "ruff failed\n  Cause: Failed to parse pyproject.toml\n" + RUFF_CLEAN,
        "error: unexpected argument '--bogus' found\n" + RUFF_CLEAN,
    ],
)
def test_a_failure_before_the_pass_line_is_not_a_pass(output: str) -> None:
    assert _ruff(output).startswith(_RUFF_SAID)
    assert "all checks passed" not in _ruff(output)


def test_a_pass_phrase_that_is_not_a_line_of_its_own_is_not_a_pass() -> None:
    reply = _ruff('print("All checks passed!")\n')
    assert reply.startswith(_RUFF_SAID)


def test_a_clean_run_with_a_warning_is_still_a_pass() -> None:
    output = "warning: No Python files found under the given path(s)\n" + RUFF_CLEAN
    assert _ruff(output) == "Ran `ruff check .` (the whole project): all checks passed."


def test_ruff_findings_in_the_arrow_format_read_the_same_way() -> None:
    reply = _verdict("ruff_check", RUFF_ARROW, rendered="ruff check .")
    assert reply == (
        "Ran `ruff check .` (the whole project): found 1 error.\n"
        "add.py:1:8: F401 [*] `os` imported but unused"
    )


def test_only_the_first_findings_are_listed() -> None:
    many = "".join(f"a.py:{n}:1: E501 Line too long\n" for n in range(1, 9))
    reply = _verdict("ruff_check", many + "Found 8 errors.\n", rendered="ruff check .")
    assert (
        reply.splitlines()[0]
        == "Ran `ruff check .` (the whole project): found 8 errors."
    )
    assert len(reply.splitlines()) == 6


def test_a_ruff_that_is_not_installed_is_said_so() -> None:
    reply = _verdict(
        "ruff_check", "zsh: command not found: ruff", rendered="ruff check ."
    )
    assert reply == (
        "Ran `ruff check .` (the whole project), but ruff was not found on the client."
    )


def test_an_empty_ruff_output_is_said_so() -> None:
    reply = _verdict("ruff_check", "", rendered="ruff check .")
    assert reply == "Ran `ruff check .` (the whole project), but it printed nothing."


def test_a_refused_ruff_permission_is_said_so() -> None:
    reply = _verdict(
        "ruff_check",
        "The user rejected permission to use this tool",
        rendered="ruff check .",
    )
    assert reply == "The ruff run was not permitted by the client (`ruff check .`)."


def test_a_mismatched_record_reports_nothing_of_the_output() -> None:
    error = "the recorded result at call_fxabc does not match the call that was issued"
    reply = _verdict("pytest", None, run_error=error)
    assert reply == (
        "The client's answer does not match the command that was issued, "
        "so nothing was reported."
    )


def test_a_run_that_could_not_be_asked_says_why() -> None:
    reply = _verdict("pytest", None, run_error="needs a serving caller")
    assert reply == "The command could not be run: needs a serving caller"


def test_an_ask_that_selected_nothing_says_so() -> None:
    select = {"ok": False, "reason": "the ask does not name a command to run"}
    deps = {"select": {"response": json.dumps(select)}, "run": {"status": "skipped"}}
    reply = _run_script(VERDICT, {"dependencies": deps})
    assert reply == "Nothing was run: the ask does not name a command to run."


def test_a_ruff_run_on_named_paths_is_not_called_the_whole_project() -> None:
    reply = _verdict("ruff_check", RUFF_CLEAN, rendered="ruff check src todo.py")
    assert reply == "Ran `ruff check src todo.py`: all checks passed."
