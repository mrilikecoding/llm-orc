"""After a two-file message, history, the recall ledger and the turn state
hold every write the client confirmed and none it did not (#123).

One assistant message carries a write per file; each is judged by its own
tool result. Drives the real turn handling the way
``test_serving_write_confirmation`` does.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.session.messages import ChatMessage
from llm_orc.web.serving.multi_write import render_write_blocks
from llm_orc.web.serving.serving_ensemble_caller import (
    ServingEnsembleCaller,
    _previous_ask,
    _recall_ledger,
    _render_context,
    _write_count_this_turn,
    _wrote_content_this_turn,
    _wrote_path_this_turn,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _write_tool_call,
    serving_client,
    serving_project,
)
from tests.unit.web.test_serving_write_confirmation import (
    _OPENCODE_OK,
    _VALIDATION_ERROR,
    _msg,
    _post,
)

_CODE = "def remove(i): return i"
_TESTS = "def test_remove(): assert 1 == 1"
_ASK = "write remove in todo/storage.py with tests"


def _two_writes(code_result: str, tests_result: str) -> list[ChatMessage]:
    """A prior build turn: one message, two writes (code first), each with
    its own client result."""
    return [
        _msg("user", _ASK),
        _msg(
            "assistant",
            tool_calls=(
                _write_tool_call("w1", "todo/storage.py", _CODE),
                _write_tool_call("w2", "tests/test_storage.py", _TESTS),
            ),
        ),
        _msg("tool", code_result, tool_call_id="w1"),
        _msg("tool", tests_result, tool_call_id="w2"),
        _msg("assistant", "done"),
        _msg("user", "now what did you build"),
    ]


def _wire(
    code_result: str, tests_result: str, then: str | None
) -> list[dict[str, Any]]:
    """The same two-write turn as request messages; ``then`` is the next
    ask, or ``None`` to end on the client's results."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": _ASK},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _write_tool_call("w1", "todo/storage.py", _CODE),
                _write_tool_call("w2", "tests/test_storage.py", _TESTS),
            ],
        },
        {"role": "tool", "tool_call_id": "w1", "content": code_result},
        {"role": "tool", "tool_call_id": "w2", "content": tests_result},
    ]
    if then is not None:
        messages += [
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": then},
        ]
    return messages


def test_history_renders_every_confirmed_write_of_one_message() -> None:
    rendered = _render_context(_two_writes(_OPENCODE_OK, _OPENCODE_OK))

    assert "[wrote todo/storage.py]" in rendered
    assert "[wrote tests/test_storage.py]" in rendered
    assert _CODE in rendered
    assert _TESTS in rendered


@pytest.mark.parametrize(
    ("code_result", "tests_result", "kept", "dropped"),
    [
        (_OPENCODE_OK, _VALIDATION_ERROR, "todo/storage.py", "tests/test_storage.py"),
        (_VALIDATION_ERROR, _OPENCODE_OK, "tests/test_storage.py", "todo/storage.py"),
    ],
    ids=["tests-refused", "code-refused"],
)
def test_history_renders_no_unconfirmed_write_of_the_message(
    code_result: str, tests_result: str, kept: str, dropped: str
) -> None:
    rendered = _render_context(_two_writes(code_result, tests_result))

    assert f"[wrote {kept}]" in rendered
    assert f"[wrote {dropped}]" not in rendered


def test_a_later_turn_is_handed_both_confirmed_writes(
    serving_client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    original = ServingEnsembleCaller._serve

    async def _spy(
        self: ServingEnsembleCaller, task: str, conversation: str = "", **kw: Any
    ) -> dict[str, Any]:
        seen.append(conversation)
        return await original(self, task, conversation, **kw)

    monkeypatch.setattr(ServingEnsembleCaller, "_serve", _spy)

    _post(serving_client, _wire(_OPENCODE_OK, _OPENCODE_OK, "now add a docstring"))

    assert "[wrote todo/storage.py]" in seen[0]
    assert "[wrote tests/test_storage.py]" in seen[0]


def test_the_ledger_records_every_confirmed_path_code_first() -> None:
    ledger = _recall_ledger(_two_writes(_OPENCODE_OK, _OPENCODE_OK))

    assert len(ledger) == 1
    assert ledger[0]["outcome"] == "shipped"
    assert ledger[0]["path"] == "todo/storage.py"
    assert ledger[0]["paths"] == ["todo/storage.py", "tests/test_storage.py"]


def test_the_ledger_holds_only_the_confirmed_path_of_a_mixed_message() -> None:
    ledger = _recall_ledger(_two_writes(_OPENCODE_OK, _VALIDATION_ERROR))

    assert len(ledger) == 1
    assert ledger[0]["path"] == "todo/storage.py"
    assert "paths" not in ledger[0]


def test_the_ledger_path_is_the_first_confirmed_when_the_code_was_refused() -> None:
    ledger = _recall_ledger(_two_writes(_VALIDATION_ERROR, _OPENCODE_OK))

    assert ledger[0]["path"] == "tests/test_storage.py"
    assert "paths" not in ledger[0]


def test_the_previous_ask_carries_every_confirmed_path() -> None:
    previous = _previous_ask(_two_writes(_OPENCODE_OK, _OPENCODE_OK))

    assert previous["path"] == "todo/storage.py"
    assert previous["paths"] == ["todo/storage.py", "tests/test_storage.py"]


def test_a_recap_lists_both_files(
    serving_client: TestClient,  # noqa: F811
) -> None:
    messages = _wire(_OPENCODE_OK, _OPENCODE_OK, "what have we built so far?")

    content = _post(serving_client, messages)["message"]["content"]

    assert "`todo/storage.py`" in content
    assert "`tests/test_storage.py`" in content


def test_a_memory_question_names_both_files_it_shipped(
    serving_client: TestClient,  # noqa: F811
) -> None:
    messages = _wire(_OPENCODE_OK, _OPENCODE_OK, "did you see my previous query?")

    content = _post(serving_client, messages)["message"]["content"]

    assert "`todo/storage.py`" in content
    assert "`tests/test_storage.py`" in content


def test_a_recap_after_a_mixed_message_lists_only_the_confirmed_file(
    serving_client: TestClient,  # noqa: F811
) -> None:
    messages = _wire(_OPENCODE_OK, _VALIDATION_ERROR, "what have we built so far?")

    content = _post(serving_client, messages)["message"]["content"]

    assert "`todo/storage.py`" in content
    assert "tests/test_storage.py" not in content


def test_turn_state_takes_the_code_write_and_counts_one_message() -> None:
    messages = _two_writes(_OPENCODE_OK, _OPENCODE_OK)[:4]

    assert _wrote_path_this_turn(messages) == "todo/storage.py"
    assert _wrote_content_this_turn(messages) == _CODE
    assert _write_count_this_turn(messages) == 1


def test_the_reply_states_each_write_from_its_own_result(
    serving_client: TestClient,  # noqa: F811
) -> None:
    messages = _wire(_OPENCODE_OK, _VALIDATION_ERROR, None)

    content = _post(serving_client, messages)["message"]["content"]

    assert "Wrote todo/storage.py." in content
    assert "Wrote tests/test_storage.py" not in content
    assert "not confirmed for tests/test_storage.py" in content


def test_an_over_cap_write_is_cut_and_marked_truncated_in_history() -> None:
    blocks = render_write_blocks(
        [
            {"filePath": "a.py", "content": "x" * 10},
            {"filePath": "tests/test_a.py", "content": "y" * 50},
        ],
        file_cap=20,
        indent=lambda body: body,
    )

    assert blocks[0] == "assistant: [wrote a.py]\n" + "x" * 10
    assert blocks[1] == "assistant: [wrote tests/test_a.py (truncated)]\n" + "y" * 20
