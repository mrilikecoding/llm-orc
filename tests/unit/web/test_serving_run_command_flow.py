"""A run ask through the REAL serving ensemble and the run-command shape.

A fake client is a message list: request one carries the ask, request two the
ask, the serve's own tool call (kept as the client got it) and the tool result.
The reply texts are the ones main's run-verdict gave for the same outputs,
derived by running main's scripts on them; the pytest outputs are recorded
from a live ladder (2026-11-30), the ruff outputs are hand-written.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from tests.unit.core.execution.memo_helpers import Sampler
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _BASH_TOOL_DEF,
    _READ_TOOL_DEF,
    _WRITE_TOOL,
    _bash_tool_call,
    serving_client,
    serving_project,
)

_TOOLS = [_WRITE_TOOL, _READ_TOOL_DEF, _BASH_TOOL_DEF]

_PYTEST_RED = (
    ".F........                                                               [100%]\n"
    "=================================== FAILURES ===================================\n"
    "___________________________ test_scale_empty_raises ____________________________\n"
    "\n"
    "test_buggy.py:11: Failed\n"
    "=========================== short test summary info ============================\n"
    "FAILED test_buggy.py::test_scale_empty_raises - Failed: DID NOT RAISE <class ...\n"
    "1 failed, 9 passed in 0.02s\n"
)
_PYTEST_RED_REPLY = (
    "Ran `pytest -q`: 1 failed, 9 passed.\n"
    "FAILED test_buggy.py::test_scale_empty_raises - Failed: DID NOT RAISE <class ..."
)
_PYTEST_GREEN = "...    [100%]\n3 passed in 0.01s\n"
_RUFF_ASK = "Run ruff check on the project and report what it finds."
_RUFF_FINDINGS = (
    "add.py:1:8: F401 [*] `os` imported but unused\n"
    "Found 1 error.\n"
    "[*] 1 fixable with the `--fix` option.\n"
)


@pytest.fixture(autouse=True)
def _seat_names_no_path() -> Iterator[Sampler]:
    """A ruff ask asks the targets seat, a model. Here it says the ask names
    no path, so these tests read the shape as it ran before the seat; the
    seat's own tests are in test_serving_run_targets_flow."""
    stub = Sampler(reply='{"paths": []}')
    with patch.object(LlmAgentRunner, "execute", stub.execute):
        yield stub


def _post(client: TestClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "ensemble-agent", "messages": messages, "tools": _TOOLS},
    )
    assert resp.status_code == 200
    choice: dict[str, Any] = resp.json()["choices"][0]
    return choice


def _ask(client: TestClient, task: str) -> dict[str, Any]:
    """Request one: the serve's single tool call."""
    choice = _post(client, [{"role": "user", "content": task}])
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 1
    call: dict[str, Any] = calls[0]
    return call


def _answer(
    client: TestClient, task: str, output: str, call: dict[str, Any]
) -> dict[str, Any]:
    return _post(
        client,
        [
            {"role": "user", "content": task},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": output},
        ],
    )


def _command(call: dict[str, Any]) -> str:
    return str(json.loads(call["function"]["arguments"])["command"])


def test_run_the_tests_asks_for_pytest_then_reports_what_main_reported(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "run the tests")
    assert call["id"].startswith("call_fx")
    assert call["function"]["name"] == "bash"
    assert _command(call) == "pytest -q"

    final = _answer(serving_client, "run the tests", _PYTEST_RED, call)
    assert final["finish_reason"] == "stop"
    assert final["message"]["content"] == _PYTEST_RED_REPLY


def test_a_green_run_reads_as_it_did_on_main(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "Run the tests.")
    final = _answer(serving_client, "Run the tests.", _PYTEST_GREEN, call)
    assert final["message"]["content"] == "Ran `pytest -q`: 3 passed."


def test_the_same_first_request_gets_a_call_with_a_new_nonce(
    serving_client: TestClient,  # noqa: F811
) -> None:
    first = _ask(serving_client, "run the tests")
    again = _ask(serving_client, "run the tests")
    assert _command(first) == _command(again)
    assert first["id"] != again["id"]


def test_named_test_files_ride_the_command(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "run test_calc.py")
    assert _command(call) == "pytest -q test_calc.py"
    final = _answer(serving_client, "run test_calc.py", _PYTEST_GREEN, call)
    assert final["message"]["content"] == "Ran `pytest -q test_calc.py`: 3 passed."


def test_ruff_asks_for_ruff_check_and_reports_a_clean_run(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, _RUFF_ASK)
    assert call["id"].startswith("call_fx")
    assert _command(call) == "ruff check ."
    final = _answer(serving_client, _RUFF_ASK, "All checks passed!\n", call)
    assert (
        final["message"]["content"]
        == "Ran `ruff check .` (the whole project): all checks passed."
    )


def test_ruff_findings_are_reported(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, _RUFF_ASK)
    final = _answer(serving_client, _RUFF_ASK, _RUFF_FINDINGS, call)
    assert final["message"]["content"] == (
        "Ran `ruff check .` (the whole project): found 1 error.\n"
        "add.py:1:8: F401 [*] `os` imported but unused"
    )


def test_an_edited_command_ends_the_turn_and_passes_nothing_on(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "run the tests")
    edited = {
        **call,
        "function": {
            **call["function"],
            "arguments": json.dumps({"command": "pytest -q elsewhere"}),
        },
    }
    final = _answer(serving_client, "run the tests", "SECRET 1 passed in 0.1s", edited)
    assert final["finish_reason"] == "stop"
    assert "SECRET" not in final["message"]["content"]
    assert "does not match" in final["message"]["content"]


def test_a_run_inside_a_fix_led_turn_still_takes_the_old_path(
    serving_client: TestClient,  # noqa: F811
) -> None:
    """The fix chain's own run keeps its random id, its [ran] block and the
    run-verdict reply: "rerun the tests" inside a fix ask does not become a
    run-command turn."""
    write = {
        "id": "call_w1",
        "type": "function",
        "function": {
            "name": "write",
            "arguments": json.dumps(
                {"filePath": "calc.py", "content": "def divide(a, b): return a / b\n"}
            ),
        },
    }
    history: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "fix the divide bug in calc.py and rerun the tests",
        },
        {"role": "assistant", "content": None, "tool_calls": [write]},
        {
            "role": "tool",
            "tool_call_id": "call_w1",
            "content": "Wrote file successfully.",
        },
    ]
    choice = _post(serving_client, history)
    run_call = choice["message"]["tool_calls"][0]
    assert not run_call["id"].startswith("call_fx")
    assert _command(run_call) == "pytest -q"

    answered = [
        *history,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_bash_tool_call("call_b1")],
        },
        {
            "role": "tool",
            "tool_call_id": "call_b1",
            "content": "FFFFF\n5 failed in 0.03s",
        },
    ]
    final = _post(serving_client, answered)
    assert final["finish_reason"] == "stop"
    assert "5 failed" in final["message"]["content"]


def test_an_earlier_effect_run_does_not_touch_a_later_fix_turn(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "run the tests")
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "run the tests"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": _PYTEST_GREEN},
        {"role": "assistant", "content": "Ran `pytest -q`: 3 passed."},
        {"role": "user", "content": "fix the divide bug in calc.py"},
    ]
    choice = _post(serving_client, history)
    assert choice["finish_reason"] == "tool_calls"
    first = choice["message"]["tool_calls"][0]
    assert first["function"]["name"] == "read"
    assert not first["id"].startswith("call_fx")


def test_a_plain_question_is_not_a_run_turn(
    serving_client: TestClient,  # noqa: F811
) -> None:
    choice = _post(
        serving_client,
        [{"role": "user", "content": "explain how todo.py stores its state"}],
    )
    assert choice["finish_reason"] == "stop"
    assert not choice["message"].get("tool_calls")
    assert "guessing" in choice["message"]["content"]


def test_a_build_ask_is_not_a_run_turn(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "write a function that adds two numbers in add.py")
    assert call["function"]["name"] == "glob"
    assert not call["id"].startswith("call_fx")


def test_an_orphan_tool_result_is_never_the_reply(
    serving_client: TestClient,  # noqa: F811
) -> None:
    """A result with the right id but no assistant call in the history."""
    call = _ask(serving_client, "run the tests")
    final = _post(
        serving_client,
        [
            {"role": "user", "content": "run the tests"},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "1 passed in 0.01s",
            },
        ],
    )
    assert final["finish_reason"] == "stop"
    assert not final["message"].get("tool_calls")
    assert final["message"]["content"] == (
        "The client did not return the call the serve issued, so nothing was reported."
    )


@pytest.mark.parametrize(
    ("task", "reply"),
    [
        (
            "run ruff format",
            'Nothing was run: the ask says "ruff format"; this serve runs '
            "`ruff check` only.",
        ),
        (
            "run ruff on calc.py then pytest",
            "Nothing was run: the ask names more than one command (pytest and "
            "ruff); one command at a time.",
        ),
        (
            "run test_caf\u00e9.py",
            'Nothing was run: "test_caf\u00e9.py" is not a test file name this '
            "serve runs.",
        ),
    ],
)
def test_an_ask_the_serve_refuses_runs_nothing_and_says_so(
    serving_client: TestClient,  # noqa: F811
    task: str,
    reply: str,
) -> None:
    choice = _post(serving_client, [{"role": "user", "content": task}])
    assert choice["finish_reason"] == "stop"
    assert not choice["message"].get("tool_calls")
    assert choice["message"]["content"] == reply


def test_a_stated_ruff_target_the_seat_does_not_name_is_the_whole_project(
    serving_client: TestClient,  # noqa: F811
) -> None:
    task = "run ruff check src/"
    call = _ask(serving_client, task)
    assert _command(call) == "ruff check ."
    final = _answer(serving_client, task, "All checks passed!\n", call)
    assert final["message"]["content"] == (
        "Ran `ruff check .` (the whole project): all checks passed."
    )


def test_file_names_in_a_pytest_ask_are_context_as_on_main(
    serving_client: TestClient,  # noqa: F811
) -> None:
    task = "run the tests, I think calc.py is broken"
    call = _ask(serving_client, task)
    assert _command(call) == "pytest -q"
    final = _answer(serving_client, task, _PYTEST_RED, call)
    assert final["message"]["content"] == _PYTEST_RED_REPLY


def test_should_i_run_ruff_is_not_a_run(
    serving_client: TestClient,  # noqa: F811
) -> None:
    choice = _post(serving_client, [{"role": "user", "content": "should I run ruff?"}])
    assert not any(
        call["id"].startswith("call_fx")
        for call in choice["message"].get("tool_calls") or []
    )


def test_a_two_megabyte_output_still_gets_a_normal_verdict(
    serving_client: TestClient,  # noqa: F811
) -> None:
    call = _ask(serving_client, "run the tests")
    noise = "x" * 99 + "\n"
    output = noise * 20_000 + _PYTEST_GREEN
    assert len(output) > 2_000_000
    final = _answer(serving_client, "run the tests", output, call)
    assert final["finish_reason"] == "stop"
    assert final["message"]["content"] == "Ran `pytest -q`: 3 passed."
