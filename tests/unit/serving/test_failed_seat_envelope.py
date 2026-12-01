"""A failed model seat still ends the round in an envelope.

The real ``build-gated`` loop with the model seats scripted (the stand-ins can
exit 1). A node is skipped when none of its dependencies succeeded, and a node
that runs under ``on_dependency_failure: run`` does not count as succeeded for
the nodes after it, so each round has an ``anchor`` node that always succeeds
and ``gather`` depends on it. The nodes that need a failed seat's output are
skipped; ``gather`` and everything after it run, the executor refuses, and the
envelope composes the refusal and the retry input.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest
import yaml

from tests.unit.serving.test_build_gated_node_times import ENSEMBLES, SCRIPTS
from tests.unit.serving.test_code_first_loop import (
    EDIT,
    FAIL,
    PRIOR,
    RIGHT,
    SEAT,
    TESTS,
    _block,
    _envelope,
    _fenced,
    _out,
    _turn,
    run_loop,
)

ROUNDS = ("build-gated-round", "build-code-first-round", "build-code-round")
NEW_FILE = "Write is_even(n) in even.py"
EVEN = "def is_even(n):\n    return n % 2 == 0\n"
EVEN_TESTS = "def test_even():\n    assert is_even(4) is True\n"
OLD_TESTS = (
    "from todo import add_todo\n\n"
    "def test_add():\n    assert add_todo([], 1, 'a') == 'a'\n"
)
# a fix-led turn whose test file in view fails: round 1 is the held round
HELD = _turn(
    _block("read todo.py", PRIOR) + _block("read test_todo.py", OLD_TESTS),
    "fix add_todo in todo.py",
)
HELD_MARKER = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"

NO_TESTS = "tests did not pass; tests inadequate to verify the requirement"
NO_TESTS_REPORT = "no test_* functions or TestCase classes found"
NO_CODE = (
    "the deliverable for todo.py no longer defines add_todo; an edit must ship"
    " the whole updated file"
)


def _agents(name: str) -> dict[str, dict[str, Any]]:
    doc = yaml.safe_load((ENSEMBLES / f"{name}.yaml").read_text())
    return {a["name"]: a for a in doc["agents"]}


def _diagnostics(saved: dict[str, Any], iteration: int) -> dict[str, Any]:
    diagnostics: dict[str, Any] = _out(saved, iteration, "envelope")["diagnostics"]
    return diagnostics


def _calls(calls: list[tuple[str, str]]) -> list[str]:
    return [name for name, _ in calls]


@pytest.mark.parametrize("round_name", ROUNDS)
def test_every_round_has_an_anchor_that_gather_depends_on(round_name: str) -> None:
    agents = _agents(round_name)

    assert agents["anchor"]["script"] == "scripts/agentic_serving/round_anchor.py"
    assert "depends_on" not in agents["anchor"]
    assert "anchor" in agents["gather"]["depends_on"]
    # the executor reads only gather, so the anchor is never taken for a contract
    assert agents["executor"]["depends_on"] == ["gather"]


def test_the_anchor_script_succeeds_and_prints_nothing_of_use() -> None:
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "round_anchor.py")],
        input="{}",
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == ""


@pytest.mark.asyncio
async def test_a_failed_test_writer_in_the_gated_round_ends_in_an_envelope() -> None:
    result, saved, calls = await run_loop(NEW_FILE, [_fenced(EVEN)], [FAIL, EVEN_TESTS])

    first = _diagnostics(saved, 1)
    assert first["accept"] is False
    assert first["accept_reason"] == NO_TESTS
    assert first["retry_input"] == (
        f"{NEW_FILE}\n\n[Previous round rejected: {NO_TESTS}."
        f" Executor report: {NO_TESTS_REPORT}."
        " Regenerate, fixing the failing tests or wrong expectations.]"
    )
    # the code-writer needs the tests, so it is not called in round 1
    assert _calls(calls) == ["test-writer", "test-writer", "code-generator"]
    # round 2 gets its attempt, with the seat working this time
    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_a_failed_code_writer_in_the_gated_round_holds_the_tests() -> None:
    result, saved, calls = await run_loop(NEW_FILE, [FAIL, _fenced(EVEN)], [EVEN_TESTS])

    first = _diagnostics(saved, 1)
    assert first["accept"] is False
    assert first["accept_reason"] == "tests did not pass"
    # the tests were not the problem: round 2 holds them
    assert first["retry_input"].endswith(
        f"{HELD_MARKER}\n```python\n  def test_even():\n"
        "      assert is_even(4) is True\n```"
    )
    assert _calls(calls) == ["test-writer", "code-generator", "code-generator"]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_a_failed_code_writer_in_the_code_first_round_skips_the_test_seat() -> (
    None
):
    result, saved, calls = await run_loop(EDIT, [FAIL, _fenced(RIGHT)], [TESTS])

    first = _diagnostics(saved, 1)
    assert first["accept"] is False
    assert first["accept_reason"] == NO_CODE
    assert "[HELD TESTS" not in first["retry_input"]
    # no candidate, so no test-writer call in round 1; round 2 is code-first
    assert _calls(calls) == ["code-generator", "code-generator", SEAT]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_a_failed_test_writer_in_the_code_first_round_ends_in_an_envelope() -> (
    None
):
    result, saved, calls = await run_loop(EDIT, [_fenced(RIGHT)], [FAIL, TESTS])

    first = _diagnostics(saved, 1)
    assert first["accept"] is False
    assert first["accept_reason"] == NO_TESTS
    assert _calls(calls) == ["code-generator", SEAT, "code-generator", SEAT]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_a_failed_code_writer_in_the_held_round_ends_in_an_envelope() -> None:
    result, saved, calls = await run_loop(HELD, [FAIL, _fenced(RIGHT)], [TESTS])

    first = _diagnostics(saved, 1)
    assert first["accept"] is False
    assert first["accept_reason"] == NO_CODE
    # the workspace's own tests are still the spec in round 2
    assert first["retry_input"].count(HELD_MARKER) == 1
    assert "add_todo([], 1, 'a') == 'a'" in first["retry_input"]
    assert _calls(calls) == ["code-generator", "code-generator"]
    assert _out(saved, 2, "accept_gate")["accept"] is True
    assert _envelope(result)["diagnostics"]["accept"] is True


@pytest.mark.asyncio
async def test_a_held_round_that_is_round_two_ends_in_an_envelope() -> None:
    """Round 1 (gated) refuses a failed code-writer and holds the tests; round
    2 is the held round and its code-writer fails too."""
    result, saved, calls = await run_loop(NEW_FILE, [FAIL], [EVEN_TESTS])

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    assert _diagnostics(saved, 2)["accept"] is False
    assert _envelope(result)["diagnostics"]["accept"] is False
    assert _envelope(result)["primary"] == ""
    assert _calls(calls) == ["test-writer", "code-generator", "code-generator"]


def _client_text(final: dict[str, Any], file: str) -> str:
    """What the client is told for a turn whose seat ended in ``final``: the
    real shape, seat-contract, form-gate and emit nodes, in order."""

    def run(script: str, deps: dict[str, Any]) -> dict[str, Any]:
        out = subprocess.run(
            [sys.executable, str(SCRIPTS / script)],
            input=json.dumps({"dependencies": deps}),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        parsed: dict[str, Any] = json.loads(out)
        return parsed

    def dep(value: dict[str, Any]) -> dict[str, str]:
        return {"response": json.dumps(value)}

    decision = {"target": "build-gated", "build": True, "file": file}
    seat = dep(final)
    contract = run("seat_contract.py", {"resolve": dep(decision), "seat": seat})
    shaped = run(
        "shape.py",
        {"resolve": dep(decision), "seat": seat, "seat_contract": dep(contract)},
    )
    gated = run("form_gate.py", {"shape": dep(shaped)})
    emitted = run("emit.py", {"form_gate": dep(gated)})
    return str(emitted["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_text", "code", "seat", "file", "reason"),
    [
        (NEW_FILE, [_fenced(EVEN)], [FAIL], "even.py", NO_TESTS),
        (NEW_FILE, [FAIL], [EVEN_TESTS], "even.py", "tests did not pass"),
        (EDIT, [FAIL], [TESTS], "todo.py", NO_CODE),
        (EDIT, [_fenced(RIGHT)], [FAIL], "todo.py", NO_TESTS),
        (HELD, [FAIL], [TESTS], "todo.py", NO_CODE),
    ],
    ids=[
        "gated-test-writer",
        "gated-code-writer",
        "code-first-code-writer",
        "code-first-test-writer",
        "held-code-writer",
    ],
)
async def test_a_seat_that_fails_in_both_rounds_is_refused_with_its_reason(
    request_text: str, code: list[str], seat: list[str], file: str, reason: str
) -> None:
    result, saved, _ = await run_loop(request_text, code, seat)

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    final = _envelope(result)
    assert final["diagnostics"]["accept"] is False
    assert final["diagnostics"]["accept_reason"] == reason
    assert _client_text(final, file) == f"Another round needed: {reason}"
