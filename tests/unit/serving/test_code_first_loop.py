"""The real ``build-gated`` loop on edit turns, with the model seats scripted.

Which round runs (by the nodes in each iteration's record), what the seats
were handed, and what round 2 is after a refused code-first round.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from tests.unit.serving.test_build_gated_node_times import (
    ENSEMBLES,
    SCRIPTS,
    _stub_ensemble,
)

_SHAPES = (
    "build-gated",
    "build-round",
    "build-gated-round",
    "build-code-round",
    "build-code-first-round",
)
SEAT = "test-writer-from-candidate"
FRESH_SEAT = "test-writer"

FAIL = "<the seat fails>"

PRIOR = "def add_todo(todos, item):\n    todos.append(item)\n"
RIGHT = (
    "def add_todo(todos, item, filename='todos.json'):\n"
    "    todos.append(item)\n"
    "    return filename\n"
)
WRONG = (
    "def add_todo(todos, item, filename='todos.json'):\n"
    "    todos.append(item)\n"
    "    return 'other'\n"
)
TESTS = (
    "def test_add_todo_returns_the_filename():\n"
    "    assert add_todo([], 'x', 'a.json') == 'a.json'\n"
)
# passes on the file as it was too: these tests do not need the edit
TESTS_OF_OLD = (
    "def test_add_todo_appends():\n"
    "    todos = []\n"
    "    add_todo(todos, 'x')\n"
    "    assert todos == ['x']\n"
)

_ROUND_ONE_ONLY = [
    "anchor",
    "code_writer",
    "gather",
    "executor",
    "existing_check",
    "accept_gate",
]
_HELD_NODES = sorted([*_ROUND_ONE_ONLY, "companion", "envelope"])
_CODE_FIRST_NODES = sorted(
    [
        "anchor",
        "code_writer",
        "candidate",
        "test_writer",
        "gather",
        "executor",
        "existing_check",
        "judge",
        "accept_gate",
        "companion",
        "envelope",
    ]
)
_GATED_NODES = sorted(
    [
        "anchor",
        "test_writer",
        "code_writer",
        "gather",
        "executor",
        "existing_check",
        "judge",
        "accept_gate",
        "companion",
        "envelope",
    ]
)


def _block(header: str, body: str) -> str:
    return f"assistant: [{header}]\n" + "".join(
        f"  {line}\n" for line in body.splitlines()
    )


def _turn(context: str, ask: str) -> str:
    return f"Conversation so far:\n{context}\n\nCurrent request: {ask}"


EDIT = _turn(
    _block("read todo.py", PRIOR), "update todo.py so add_todo returns the filename"
)


def _fenced(code: str) -> str:
    return f"```python\n{code}```"


def _scripted(name: str, log: Path, outputs: list[str]) -> str:
    """A stand-in whose nth call prints outputs[n] (the last one repeats)."""
    return (
        "import json, pathlib, sys\n"
        "text = sys.stdin.read()\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "with log.open('a') as f:\n"
        f"    f.write(json.dumps([{name!r}, text]) + '\\n')\n"
        "n = sum(1 for line in log.read_text().splitlines()\n"
        f"        if json.loads(line)[0] == {name!r})\n"
        f"outputs = {outputs!r}\n"
        "out = outputs[min(n, len(outputs)) - 1]\n"
        f"if out == {FAIL!r}:\n"
        "    sys.exit(1)\n"
        "print(out)\n"
    )


async def run_loop(
    request: str,
    code: list[str],
    seat: list[str],
    entry: str = "build-gated",
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[str, str]]]:
    """Run build-gated with the model seats scripted (the nth call of a seat
    prints its nth output). Returns (result, saved record, [(seat, input)])."""
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        ens = proj / "ensembles"
        ens.mkdir()
        scripts = proj / "scripts" / "agentic_serving"
        scripts.parent.mkdir()
        shutil.copytree(SCRIPTS, scripts)
        for shape in _SHAPES:
            shutil.copy(ENSEMBLES / f"{shape}.yaml", ens / f"{shape}.yaml")
        log = proj / "seats.log"
        for name, outputs in (
            ("code-generator", code),
            (SEAT, seat),
            (FRESH_SEAT, seat),
        ):
            stub = f"stub_{name.replace('-', '_')}.py"
            (scripts / stub).write_text(_scripted(name, log, outputs))
            (ens / f"{name}.yaml").write_text(_stub_ensemble(name, stub))
        config = EnsembleLoader().load_from_file(str(ens / f"{entry}.yaml"))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        artifacts = Mock()
        with patch.object(executor, "_artifact_manager", artifacts):
            result = await executor.execute(config, request)
        saved: dict[str, Any] = artifacts.save_execution_results.call_args.args[1]
        rows = [json.loads(line) for line in log.read_text().splitlines()]
    return result, saved, [(str(n), _seen(str(t))) for n, t in rows]


def _seen(raw: str) -> str:
    """The text a child-ensemble seat was given: its script stand-in gets it
    inside the child's JSON input."""
    payload = json.loads(raw)
    return str(payload["input"]) if isinstance(payload, dict) else raw


def _nodes(saved: dict[str, Any], iteration: int) -> list[str]:
    entry = next(e for e in saved["loop_iterations"] if e["iteration"] == iteration)
    return sorted(entry["results"]["dispatch"]["results"])


def _out(saved: dict[str, Any], iteration: int, node: str) -> dict[str, Any]:
    entry = next(e for e in saved["loop_iterations"] if e["iteration"] == iteration)
    nodes = entry["results"]["dispatch"]["results"]
    parsed: dict[str, Any] = json.loads(nodes[node]["response"])
    return parsed


def _envelope(result: dict[str, Any]) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(result["results"]["unwrap"]["response"])
    return parsed


@pytest.mark.asyncio
async def test_an_edit_turn_runs_the_code_first_round_through_the_loop() -> None:
    result, saved, calls = await run_loop(EDIT, [_fenced(RIGHT)], [TESTS])

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1]
    assert _nodes(saved, 1) == _CODE_FIRST_NODES
    # the code-writer ran on the round input alone, then the seat got the
    # candidate as plain code (not an escaped execution record)
    assert [n for n, _ in calls] == ["code-generator", SEAT]
    assert calls[0][1] == EDIT
    assert "Agent candidate (Candidate):\n" + RIGHT.strip() in calls[1][1]
    assert "\\n" not in calls[1][1]
    # the verdict and the deliverable
    gate = _out(saved, 1, "accept_gate")
    assert gate["accept"] is True, gate
    envelope = _envelope(result)
    assert envelope["diagnostics"]["accept"] is True
    assert envelope["primary"].strip() == RIGHT.strip()
    assert _out(saved, 1, "gather")["prior_status"] == "known"


@pytest.mark.asyncio
async def test_a_new_file_turn_runs_the_released_round() -> None:
    right = "def is_even(n):\n    return n % 2 == 0\n"
    tests = "def test_even():\n    assert is_even(4) is True\n"
    result, saved, calls = await run_loop(
        "Write is_even(n) in even.py", [_fenced(right)], [tests]
    )

    assert _nodes(saved, 1) == _GATED_NODES
    assert SEAT not in [n for n, _ in calls]
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_an_edit_with_an_unknown_prior_runs_the_released_round() -> None:
    cut = _turn(_block("read todo.py (truncated)", "def add_todo("), "update todo.py")
    _, saved, calls = await run_loop(cut, [_fenced(RIGHT)], [TESTS])

    assert _nodes(saved, 1) == _GATED_NODES
    assert SEAT not in [n for n, _ in calls]
    assert _out(saved, 1, "gather")["prior_status"] == "unknown"


@pytest.mark.asyncio
async def test_a_refused_round_with_adequate_tests_is_held_in_round_two() -> None:
    """Round 1: the candidate is wrong, the tests are sound. Round 2 holds
    the tests and regenerates only the code (the held round)."""
    result, saved, calls = await run_loop(
        EDIT, [_fenced(WRONG), _fenced(RIGHT)], [TESTS]
    )

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    assert _nodes(saved, 1) == _CODE_FIRST_NODES
    assert _out(saved, 1, "accept_gate")["accept"] is False
    carried = _out(saved, 1, "envelope")["diagnostics"]["retry_input"]
    assert "[HELD TESTS: round 1 spec; regenerate ONLY the code]" in carried
    assert _nodes(saved, 2) == _HELD_NODES
    # the seat ran once, in round 1; round 2's code-writer saw the held tests
    assert [n for n, _ in calls] == ["code-generator", SEAT, "code-generator"]
    assert "def test_add_todo_returns_the_filename" in calls[2][1]
    assert _out(saved, 2, "executor")["tests"] == _out(saved, 1, "executor")["tests"]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["primary"].strip() == RIGHT.strip()


@pytest.mark.asyncio
async def test_tests_not_worth_holding_send_round_two_code_first_again() -> None:
    """Round 1's tests pass on the file as it was, so they do not need the
    edit: no sentinel, a fresh round 2, which routes code-first again."""
    _, saved, calls = await run_loop(EDIT, [_fenced(RIGHT)], [TESTS_OF_OLD, TESTS])

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    assert _out(saved, 1, "accept_gate")["accept"] is False
    retry = _out(saved, 1, "envelope")["diagnostics"]["retry_input"]
    assert "[HELD TESTS" not in retry
    assert _nodes(saved, 2) == _CODE_FIRST_NODES
    assert [n for n, _ in calls] == ["code-generator", SEAT] * 2
    assert _out(saved, 2, "accept_gate")["accept"] is True


COMPANION = _turn(
    _block("read todo.py", PRIOR) + _block("read test_todo.py", "x = 1"),
    "In todo.py add a filename parameter to add_todo and return it. "
    "Add tests for it in test_todo.py.",
)


@pytest.mark.asyncio
async def test_a_companion_edit_goes_code_first_and_still_ships_its_tests() -> None:
    _, saved, _ = await run_loop(COMPANION, [_fenced(RIGHT)], [TESTS])

    assert _nodes(saved, 1) == _CODE_FIRST_NODES
    companion = _out(saved, 1, "companion")
    assert companion["companion"] is True, companion
    assert companion["tests_file"] == "test_todo.py"
    assert "def test_add_todo_returns_the_filename" in companion["content"]
    assert _out(saved, 1, "accept_gate")["accept"] is True


@pytest.mark.asyncio
async def test_an_existing_tests_turn_is_held_and_never_code_first() -> None:
    old_tests = (
        "from todo import add_todo\n\n"
        "def test_add():\n    assert add_todo([], 1, 'a') == 'a'\n"
    )
    request = _turn(
        _block("read todo.py", PRIOR) + _block("read test_todo.py", old_tests),
        "fix add_todo in todo.py",
    )
    _, saved, calls = await run_loop(request, [_fenced(RIGHT)], [TESTS])

    assert _nodes(saved, 1) == _HELD_NODES
    assert [n for n, _ in calls] == ["code-generator"]
    assert _out(saved, 1, "gather")["existing_tests"] is True


def _refusal(result: dict[str, Any]) -> dict[str, Any]:
    """A round's own envelope diagnostics, from the root result of a run of
    the round itself."""
    envelope: dict[str, Any] = json.loads(result["results"]["envelope"]["response"])
    diagnostics: dict[str, Any] = envelope["diagnostics"]
    return diagnostics


@pytest.mark.asyncio
async def test_a_failed_code_writer_ends_the_round_in_a_refusal_envelope() -> None:
    result, saved, calls = await run_loop(EDIT, [FAIL, _fenced(RIGHT)], [TESTS])

    assert _nodes(saved, 1) == _CODE_FIRST_NODES
    gate = _out(saved, 1, "accept_gate")
    assert gate["accept"] is False, gate
    diagnostics = _out(saved, 1, "envelope")["diagnostics"]
    assert diagnostics["accept"] is False
    # no candidate, so the test-writer is not asked for tests of one: round 1
    # is the code-writer alone, and the seat's one call is round 2's
    assert [n for n, _ in calls] == ["code-generator", "code-generator", SEAT]
    # the retry is real: round 2 gets a second attempt and is accepted
    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["primary"].strip() == RIGHT.strip()
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_the_refusal_names_the_same_reason_as_the_released_round() -> None:
    """The released round asked its test-writer first, so its report is about
    tests that could not load; here there are no tests at all. The reason the
    gate refuses with is the same."""
    released, _, _ = await run_loop(EDIT, [FAIL], [TESTS], "build-gated-round")
    _, saved, _ = await run_loop(EDIT, [FAIL], [TESTS])

    expected = _refusal(released)
    assert expected["accept"] is False
    diagnostics = _out(saved, 1, "envelope")["diagnostics"]
    assert diagnostics["accept"] is False
    assert diagnostics["accept_reason"] == expected["accept_reason"]
    assert "[HELD TESTS" not in diagnostics["retry_input"]


@pytest.mark.asyncio
async def test_a_code_writer_that_keeps_failing_never_accepts_anything() -> None:
    """No candidate and so no tests: refused in both rounds, each with an
    envelope."""
    result, saved, calls = await run_loop(EDIT, [FAIL], [TESTS_OF_OLD])

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    for iteration in (1, 2):
        assert _nodes(saved, iteration) == _CODE_FIRST_NODES
        assert _out(saved, iteration, "accept_gate")["accept"] is False
        assert _out(saved, iteration, "envelope")["diagnostics"]["accept"] is False
    assert _envelope(result)["diagnostics"]["accept"] is False
    assert _envelope(result)["primary"] == ""


@pytest.mark.asyncio
async def test_a_failed_test_writer_still_ends_in_a_refusal_envelope() -> None:
    _, saved, _ = await run_loop(EDIT, [_fenced(RIGHT)], [FAIL])

    assert _out(saved, 1, "envelope")["diagnostics"]["accept"] is False
    assert "gather" in _nodes(saved, 1)
