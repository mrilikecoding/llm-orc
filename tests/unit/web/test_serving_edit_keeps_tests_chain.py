"""An accepted edit never leaves an existing test of the workspace failing.

Recorded 2026-12-03 (edit battery, ask o): "Rename TodoStore.complete to
mark_done and update every caller, including the tests." The serve read only
``todo/storage.py``, wrote the renamed file, and said "Wrote todo/storage.py."
while ``tests/test_storage.py`` still called ``complete``.

Whole edit turns through the real chain over HTTP, with the two model seats
scripted (the stand-ins of the existing-tests chain test) and the recorded
candidate as the code-writer's answer. The client answers glob and read calls
from ``files`` and the tests read what it was asked for.
"""

from __future__ import annotations

import json
from typing import Any

from tests.unit.serving.test_serving_existing_tests_check import (
    ASK,
    CALLS_COMPLETE,
    CAPTURED_NOTICE,
    LEAVES_COMPLETE_ALONE,
    RENAME_TESTS,
    RENAMED,
    STORAGE,
    TEST_PATH,
)
from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _BASH_TOOL_DEF,
    _GLOB_TOOL_DEF,
    _READ_TOOL_DEF,
    _WRITE_TOOL,
    serving_project,
)
from tests.unit.web.test_serving_existing_tests_spec_chain import (  # noqa: F401
    Seats,
    _make,
    seats,
)

INIT = '"""The todo package."""\n'
KEEPS_COMPLETE = RENAMED.rstrip("\n") + "\n\n    complete = mark_done\n"


def _files(tests: str | None) -> dict[str, str]:
    files = {"todo/__init__.py": INIT, "todo/storage.py": STORAGE}
    if tests is not None:
        files[TEST_PATH] = tests
    return files


def _steps(client: Client) -> list[str]:
    """Each client round trip as ``tool path`` (a glob has no path)."""
    steps = []
    for batch in client.batches:
        for call in batch:
            args = json.loads(call["function"]["arguments"])
            steps.append(f"{call['function']['name']} {args.get('filePath', '')}")
    return steps


def _written(client: Client) -> bool:
    return any(step.startswith("write") for step in _steps(client))


def _preamble(client: Client) -> str:
    return str(client.last.get("content") or "")


def test_a_rename_that_breaks_an_existing_test_is_written_with_the_notice(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [RENAMED], RENAME_TESTS)
    client = Client(http, _files(CALLS_COMPLETE))

    final = client.ask(ASK)

    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final
    assert _preamble(client) == CAPTURED_NOTICE
    assert _steps(client) == [
        "read todo/storage.py",
        "glob ",
        "read tests/test_storage.py",
        "write todo/storage.py",
    ]


def test_the_check_causes_no_retry_and_steers_no_round(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [RENAMED], RENAME_TESTS)
    client = Client(http, _files(CALLS_COMPLETE))

    client.ask(ASK)

    assert len(seats.code_writer_inputs()) == 1
    assert seats.test_writer_calls() == 1
    assert "breaks" not in seats.code_writer_inputs()[0]


def test_a_candidate_that_keeps_the_old_name_too_is_written_with_no_notice(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [KEEPS_COMPLETE], RENAME_TESTS)
    client = Client(http, _files(CALLS_COMPLETE))

    final = client.ask(ASK)

    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final
    assert "mark_done" in client.writes()[0][1]
    assert _preamble(client) == ""


def test_a_test_file_the_edit_leaves_alone_is_written_with_no_notice(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [RENAMED], RENAME_TESTS)
    client = Client(http, _files(LEAVES_COMPLETE_ALONE))

    final = client.ask(ASK)

    assert "read tests/test_storage.py" in _steps(client)
    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final
    assert _preamble(client) == ""


FLAT_TESTS = CALLS_COMPLETE.replace("todo.storage", "storage")
FLAT_ASK = "Fix the complete method in storage.py: rename it to mark_done."


def test_a_fix_led_turn_says_it_before_the_write_and_the_run_follows(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    """A fix-led turn is checked too (its test file is read by the fix
    route). The notice is the gate's fact before the write; the client's run
    after the write is asked for as before and reports on its own."""
    http = _make(chain, seats, [RENAMED], RENAME_TESTS)
    files = {"storage.py": STORAGE, "test_storage.py": FLAT_TESTS}
    client = Client(http, files)

    final = client.ask(FLAT_ASK)

    assert [p for p, _ in client.writes()] == ["storage.py"], final
    assert _preamble(client) == (
        "test_storage.py::test_complete_marks_done passes on the file as it is "
        "and fails with this change."
    )
    write = client.last["tool_calls"][0]
    follow = http.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": [
                *client.messages,
                {
                    "role": "assistant",
                    "content": client.last["content"],
                    "tool_calls": [write],
                },
                {
                    "role": "tool",
                    "tool_call_id": write["id"],
                    "content": "Wrote file successfully.",
                },
            ],
            "tools": [_WRITE_TOOL, _READ_TOOL_DEF, _GLOB_TOOL_DEF, _BASH_TOOL_DEF],
        },
    ).json()["choices"][0]["message"]
    assert follow["tool_calls"][0]["function"]["name"] == "bash", follow


def test_the_seats_see_the_test_file_the_gate_will_run(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [KEEPS_COMPLETE], RENAME_TESTS)
    client = Client(http, _files(CALLS_COMPLETE))

    client.ask(ASK)

    assert "def test_complete_marks_done" in seats.code_writer_inputs()[0]


def test_a_target_with_no_test_file_in_the_listing_reads_no_test_file(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [RENAMED], RENAME_TESTS)
    client = Client(http, _files(None))

    final = client.ask(ASK)

    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final
    assert not any("test_" in step for step in _steps(client))


def test_a_write_the_client_refuses_ends_not_confirmed_and_the_notice_stays_true(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    http = _make(chain, seats, [RENAMED], RENAME_TESTS)
    client = Client(http, _files(CALLS_COMPLETE))
    client.ask(ASK)
    write = client.last["tool_calls"][0]

    follow = http.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": [
                *client.messages,
                {
                    "role": "assistant",
                    "content": client.last["content"],
                    "tool_calls": [write],
                },
                {
                    "role": "tool",
                    "tool_call_id": write["id"],
                    "content": "Error: the user rejected this write.",
                },
            ],
            "tools": [_WRITE_TOOL, _READ_TOOL_DEF, _GLOB_TOOL_DEF],
        },
    ).json()["choices"][0]["message"]

    assert _preamble(client) == CAPTURED_NOTICE
    assert "passes on the file as it is" in _preamble(client)
    assert str(follow["content"]).startswith("Write not confirmed for todo/storage.py")
