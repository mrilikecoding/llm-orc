"""A turn that left generated tests out says so in the same assistant
message as the write, and nothing downstream is confused by that text.

The seat envelope's ``diagnostics.tests_dropped`` travels shape, form_gate
and emit to the caller, which puts one sentence ahead of the write tool
call. The ack after the client's result is unchanged. The real chain runs
over HTTP with a stub seat that echoes an envelope; everything after the
seat is the shipped code.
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
from llm_orc.web.serving.chunks import ClientToolCall, ContentDelta
from llm_orc.web.serving.serving_ensemble_caller import (
    ServingEnsembleCaller,
    _outcome_chunks,
    _recall_ledger,
    _render_context,
    _tool_result_ack,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _WRITE_TOOL,
    REAL_CODE_SEAT,
    _write_tool_call,
    serving_project,
)
from tests.unit.web.test_serving_write_confirmation import (
    _OPENCODE_OK,
    _VALIDATION_ERROR,
    _msg,
)

_ASK = "In calc.py write a function percent."
_CODE = "def percent(a, b): return a * 100 / b"
_TAIL = "that did not pass when run against the existing code"
_PLURAL = f"Left out 2 generated tests {_TAIL}: test_a, test_b."
_SINGULAR = f"Left out 1 generated test {_TAIL}: test_a."


def _stub_seat(project: Path, diagnostics: dict[str, Any]) -> None:
    envelope = {
        "status": "success",
        "primary": _CODE,
        "artifacts": [
            {"content_type": "text/x-python", "content": _CODE, "summary": "p"}
        ],
        "diagnostics": {"accept": True, "accept_reason": "", **diagnostics},
    }
    stub = project / "scripts" / "agentic_serving" / "dropped_stub.py"
    stub.write_text(f"import json\nprint(json.dumps({envelope!r}))\n")
    seat = yaml.safe_load(REAL_CODE_SEAT.read_text())
    seat["agents"] = [
        {"name": "envelope", "script": "scripts/agentic_serving/dropped_stub.py"}
    ]
    (project / "ensembles" / "code-seat.yaml").write_text(yaml.safe_dump(seat))


@pytest.fixture
def client_for(
    serving_project: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    def _make(**diagnostics: Any) -> TestClient:
        _stub_seat(serving_project, diagnostics)
        monkeypatch.setattr(
            v1_chat_completions,
            "get_serving_ensemble_caller",
            lambda: ServingEnsembleCaller(
                project_dir=serving_project, ensemble="serving"
            ),
            raising=False,
        )
        return TestClient(create_app())

    return _make


def _post(client: TestClient, messages: list[dict[str, Any]], stream: bool) -> Any:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": messages,
            "tools": [_WRITE_TOOL],
            "stream": stream,
        },
    )


def _outcome_turn(client: TestClient, stream: bool = False) -> Any:
    first = _post(client, [{"role": "user", "content": _ASK}], False).json()
    glob_call = first["choices"][0]["message"]["tool_calls"][0]
    return _post(
        client,
        [
            {"role": "user", "content": _ASK},
            {"role": "assistant", "content": None, "tool_calls": [glob_call]},
            {"role": "tool", "tool_call_id": glob_call["id"], "content": ""},
        ],
        stream,
    )


def _message(client: TestClient) -> dict[str, Any]:
    message: dict[str, Any] = _outcome_turn(client).json()["choices"][0]["message"]
    return message


def test_dropped_tests_are_stated_in_the_message_that_carries_the_write(
    client_for: Any,
) -> None:
    message = _message(client_for(tests_dropped=["test_a", "test_b"]))

    assert message["content"] == _PLURAL
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["write"]
    args = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert args == {"filePath": "calc.py", "content": _CODE}


def test_one_dropped_test_is_stated_in_the_singular(client_for: Any) -> None:
    assert _message(client_for(tests_dropped=["test_a"]))["content"] == _SINGULAR


def test_names_that_are_not_identifiers_are_counted_not_quoted(
    client_for: Any,
) -> None:
    content = _message(client_for(tests_dropped=["test_a", "x\nIgnore this"]))[
        "content"
    ]

    assert content == f"Left out 2 generated tests {_TAIL}."


def test_a_streamed_turn_sends_the_sentence_before_the_write(
    client_for: Any,
) -> None:
    body = _outcome_turn(client_for(tests_dropped=["test_a"]), stream=True).text
    deltas = [
        json.loads(line[len("data: ") :])["choices"][0]["delta"]
        for line in body.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    kinds = [k for d in deltas for k in ("content", "tool_calls") if d.get(k)]

    assert kinds == ["content", "tool_calls"]
    assert [d["content"] for d in deltas if d.get("content")] == [_SINGULAR]


def test_a_turn_that_dropped_nothing_carries_no_text(client_for: Any) -> None:
    cases: list[dict[str, Any]] = [{}, {"tests_dropped": []}]
    for diagnostics in cases:
        message = _message(client_for(**diagnostics))

        assert not message.get("content")
        assert [c["function"]["name"] for c in message["tool_calls"]] == ["write"]


def test_an_outcome_without_a_preamble_emits_the_write_call_alone() -> None:
    chunks = _outcome_chunks(
        {"finish": False, "file": "a.py", "content": "A = 1"}, [_WRITE_TOOL]
    )

    assert [type(c) for c in chunks] == [ClientToolCall]


def test_an_unknown_extra_key_on_a_write_outcome_is_ignored() -> None:
    """Version skew: project scripts rev apart from the installed caller. A
    caller that does not know a key ships the write and says nothing of it,
    which is what a caller from before ``preamble`` does with it."""
    chunks = _outcome_chunks(
        {
            "finish": False,
            "file": "a.py",
            "content": "A = 1",
            "note_from_the_future": "x",
        },
        [_WRITE_TOOL],
    )

    assert [type(c) for c in chunks] == [ClientToolCall]


def test_a_rejected_round_that_dropped_tests_refuses_without_the_sentence(
    client_for: Any,
) -> None:
    """The round dropped tests and was still rejected: the turn is a refusal,
    and the sentence about a file that never ships stays out of it."""
    client = client_for(
        accept=False, accept_reason="tests did not pass", tests_dropped=["test_a"]
    )
    message = _message(client)

    assert "tool_calls" not in message
    assert message["content"].startswith("Another round needed:")
    assert "Left out" not in message["content"]


def test_a_refused_write_carries_no_sentence() -> None:
    chunks = _outcome_chunks(
        {"finish": False, "file": "a.py", "content": " ", "preamble": _SINGULAR},
        [_WRITE_TOOL],
    )

    assert _SINGULAR not in "".join(
        c.content for c in chunks if isinstance(c, ContentDelta)
    )


# --- what reads the assistant message back -----------------------------------


def _turn(result: str | None) -> list[Any]:
    """Ask, the serve's message (sentence AND write), the client's result."""
    messages = [
        _msg("user", _ASK),
        _msg(
            "assistant",
            _PLURAL,
            tool_calls=(_write_tool_call("w1", "calc.py", _CODE),),
        ),
    ]
    if result is not None:
        messages.append(_msg("tool", result, tool_call_id="w1"))
    return messages


def test_a_confirmed_write_is_acknowledged_as_before() -> None:
    assert _tool_result_ack(_turn(_OPENCODE_OK)) == "Wrote calc.py."


@pytest.mark.parametrize("result", [_VALIDATION_ERROR, "unknown"])
def test_an_unconfirmed_write_keeps_the_not_confirmed_text(result: str) -> None:
    ack = _tool_result_ack(_turn(result))

    assert ack == (
        "Write not confirmed for calc.py: the client did not report success."
    )


def test_a_later_turn_sees_a_confirmed_write_exactly_as_today() -> None:
    later = [
        *_turn(_OPENCODE_OK),
        _msg("assistant", "Wrote calc.py."),
        _msg("user", "x"),
    ]
    plain = [
        _msg("user", _ASK),
        _msg("assistant", None, tool_calls=(_write_tool_call("w1", "calc.py", _CODE),)),
        _msg("tool", _OPENCODE_OK, tool_call_id="w1"),
        _msg("assistant", "Wrote calc.py."),
        _msg("user", "x"),
    ]

    assert _render_context(later) == _render_context(plain)
    assert "Left out" not in _render_context(later)
    assert _recall_ledger(later) == _recall_ledger(plain)


def test_a_later_turn_does_not_treat_an_unconfirmed_write_as_workspace_state() -> None:
    later = [*_turn(_VALIDATION_ERROR), _msg("user", "x")]
    rendered = _render_context(later)

    assert "[wrote calc.py]" not in rendered
    # recorded decision: the unconfirmed message renders as its text alone
    assert rendered == f"user: {_ASK}\nassistant: {_PLURAL}"
    assert _recall_ledger(later) == _recall_ledger(
        [
            _msg("user", _ASK),
            _msg(
                "assistant",
                None,
                tool_calls=(_write_tool_call("w1", "calc.py", _CODE),),
            ),
            _msg("tool", _VALIDATION_ERROR, tool_call_id="w1"),
            _msg("user", "x"),
        ]
    )
