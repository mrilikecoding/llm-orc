"""A two-file build outcome reaches the client as one message with one write
per file, code first, or not at all (#123, "Carrying N files").

The real serving ensemble runs over HTTP. The code seat is a test-only stub
that echoes a two-artifact envelope (the code, then a tests file marked
``role: tests``), because nothing in the shipped graph produces a second file
yet. Everything after the seat is the real chain: seat_contract, shape,
form_gate, emit, and the caller that turns the outcome into tool calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from llm_orc.web.api import v1_chat_completions
from llm_orc.web.server import create_app
from llm_orc.web.serving.chunks import ClientToolCall
from llm_orc.web.serving.serving_ensemble_caller import (
    ServingEnsembleCaller,
    _outcome_chunks,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _WRITE_TOOL,
    REAL_CODE_SEAT,
    serving_project,
)

_ASK = (
    "In todo/storage.py write a function remove. "
    "Add tests for it in tests/test_storage.py."
)
_CODE = "def remove(todo_id): return todo_id"
_TESTS = "def test_remove(): assert 1 == 1"
_OK = "Wrote file successfully."


def _stub_seat(project: Path, tests_content: str, seat_path: str | None) -> None:
    """Replace the code seat's agents with one echo of a two-artifact
    envelope; keep the real seat contract."""
    artifacts: list[dict[str, Any]] = [
        {"content_type": "text/x-python", "content": _CODE, "summary": "remove"}
    ]
    tests: dict[str, Any] = {
        "content_type": "text/x-python",
        "role": "tests",
        "content": tests_content,
        "summary": "tests",
    }
    if seat_path is not None:
        tests["path"] = seat_path
    artifacts.append(tests)
    envelope = {
        "status": "success",
        "primary": _CODE,
        "artifacts": artifacts,
        "diagnostics": {"accept": True, "accept_reason": ""},
    }
    stub = project / "scripts" / "agentic_serving" / "two_file_stub.py"
    stub.write_text(f"import json\nprint(json.dumps({envelope!r}))\n")
    seat = yaml.safe_load(REAL_CODE_SEAT.read_text())
    seat["agents"] = [
        {"name": "envelope", "script": "scripts/agentic_serving/two_file_stub.py"}
    ]
    (project / "ensembles" / "code-seat.yaml").write_text(yaml.safe_dump(seat))


@pytest.fixture
def client_for(
    serving_project: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    def _make(tests_content: str = _TESTS, seat_path: str | None = None) -> Any:
        _stub_seat(serving_project, tests_content, seat_path)

        def _caller() -> ServingEnsembleCaller:
            return ServingEnsembleCaller(
                project_dir=serving_project, ensemble="serving"
            )

        monkeypatch.setattr(
            v1_chat_completions, "get_serving_ensemble_caller", _caller, raising=False
        )
        return TestClient(create_app())

    return _make


def _post(
    client: TestClient, messages: list[dict[str, Any]], stream: bool = False
) -> Any:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": messages,
            "tools": [_WRITE_TOOL],
            "stream": stream,
        },
    )


def _outcome_turn(client: TestClient, stream: bool = False, ask: str = _ASK) -> Any:
    """Drive the ask through its glob round to the build outcome."""
    first = _post(client, [{"role": "user", "content": ask}]).json()
    glob_call = first["choices"][0]["message"]["tool_calls"][0]
    assert glob_call["function"]["name"] == "glob"
    return _post(
        client,
        [
            {"role": "user", "content": ask},
            {"role": "assistant", "content": None, "tool_calls": [glob_call]},
            {"role": "tool", "tool_call_id": glob_call["id"], "content": ""},
        ],
        stream=stream,
    )


def _streamed_tool_calls(body: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for line in body.splitlines():
        if not line.startswith("data: ") or line.endswith("[DONE]"):
            continue
        delta = json.loads(line[len("data: ") :])["choices"][0]["delta"]
        calls.extend(delta.get("tool_calls") or [])
    return calls


def _by_path(calls: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (
            json.loads(c["function"]["arguments"])["filePath"],
            json.loads(c["function"]["arguments"])["content"],
        )
        for c in calls
    ]


def test_a_two_file_outcome_is_one_message_with_one_write_per_file(
    client_for: Any,
) -> None:
    choice = _outcome_turn(client_for()).json()["choices"][0]

    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["write", "write"]
    assert _by_path(calls) == [
        ("todo/storage.py", _CODE),
        ("tests/test_storage.py", _TESTS),
    ]
    assert len({c["id"] for c in calls}) == 2


def test_a_streamed_two_file_outcome_carries_both_writes_code_first(
    client_for: Any,
) -> None:
    response = _outcome_turn(client_for(), stream=True)

    assert _by_path(_streamed_tool_calls(response.text)) == [
        ("todo/storage.py", _CODE),
        ("tests/test_storage.py", _TESTS),
    ]


def test_an_invalid_second_file_puts_nothing_on_the_wire(client_for: Any) -> None:
    """The whole chain with a fault in the middle: the second file does not
    parse, so neither file reaches the client, streamed or not."""
    for stream in (False, True):
        response = _outcome_turn(client_for(tests_content="def test_x(:"), stream)

        assert response.status_code == 200
        assert _tool_names(response, stream) == []
        assert "tests/test_storage.py" in response.text
        assert "Build refused" in response.text


def test_a_path_the_seat_puts_on_the_tests_artifact_is_never_used(
    client_for: Any,
) -> None:
    response = _outcome_turn(client_for(seat_path="/etc/cron.d/x.py"))

    calls = response.json()["choices"][0]["message"]["tool_calls"]
    assert [path for path, _ in _by_path(calls)] == [
        "todo/storage.py",
        "tests/test_storage.py",
    ]


def test_an_ask_naming_a_path_that_leaves_the_workspace_puts_nothing_on_the_wire(
    client_for: Any,
) -> None:
    ask = (
        "In todo/storage.py write a function remove. "
        "Add tests for it in tests/../../test_x.py."
    )
    for stream in (False, True):
        response = _outcome_turn(client_for(), stream, ask)

        assert _tool_names(response, stream) == []
        assert "Build refused" in response.text
        assert "leaves the workspace" in response.text


def _tool_names(response: Any, stream: bool) -> list[str]:
    if stream:
        return [c["function"]["name"] for c in _streamed_tool_calls(response.text)]
    calls = response.json()["choices"][0]["message"].get("tool_calls") or []
    return [c["function"]["name"] for c in calls]


def _chunk_kinds(outcome: dict[str, Any]) -> list[str]:
    return [type(c).__name__ for c in _outcome_chunks(outcome, [_WRITE_TOOL])]


def test_an_empty_entry_refuses_the_whole_turn_at_the_caller() -> None:
    chunks = _outcome_chunks(
        {
            "finish": False,
            "writes": [
                {"file": "a.py", "content": "A = 1"},
                {"file": "tests/test_a.py", "content": "  "},
            ],
        },
        [_WRITE_TOOL],
    )

    assert [type(c).__name__ for c in chunks] == ["ContentDelta", "Completion"]
    assert "tests/test_a.py" in str(chunks[0])


def test_a_writes_outcome_with_a_non_dict_entry_is_refused() -> None:
    assert _chunk_kinds({"finish": False, "writes": ["a.py"]}) == [
        "ContentDelta",
        "Completion",
    ]


def test_a_valid_entry_beside_a_non_dict_entry_still_refuses_the_whole_turn() -> None:
    """One bad entry must not shrink the turn to the entries that look fine."""
    chunks = _outcome_chunks(
        {
            "finish": False,
            "writes": [{"file": "a.py", "content": "A = 1"}, "tests/test_a.py"],
        },
        [_WRITE_TOOL],
    )

    assert [type(c).__name__ for c in chunks] == ["ContentDelta", "Completion"]


def test_an_old_style_outcome_still_writes_once() -> None:
    chunks = _outcome_chunks(
        {"finish": False, "file": "a.py", "content": "A = 1"}, [_WRITE_TOOL]
    )

    assert [type(c).__name__ for c in chunks] == ["ClientToolCall"]
    call = chunks[0]
    assert isinstance(call, ClientToolCall)
    assert len(call.tool_calls) == 1
