"""The serving caller answers a ``client: run`` node through the client.

A small fixture ensemble (pick -> run -> emit) goes through the real caller and
endpoint with a fake client that is just a message list. Request one must end
in a tool call whose id is a hash of the call; request two carries the tool
result and must end in the final answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.session.messages import ChatMessage
from llm_orc.web.api import v1_chat_completions
from llm_orc.web.server import create_app
from llm_orc.web.serving import client_effects
from llm_orc.web.serving.serving_ensemble_caller import (
    _RUN_OUTPUT_CAP,
    ServingEnsembleCaller,
    _render_context,
    _tool_result_ack,
)
from tests.unit.web.test_serving_ensemble_endpoint import (
    _BASH_TOOL_DEF,
    _READ_TOOL_DEF,
)

_FX_ENSEMBLE = """\
name: fx
description: pick a command, ask the client to run it, report the output
agents:
  - name: pick
    script: scripts/fx_pick.py
  - name: run
    client: run
    command: "${pick.command}"
    args: "${pick.args}"
    depends_on: [pick]
  - name: emit
    script: scripts/fx_emit.py
    depends_on: [run]
    on_dependency_failure: run
"""

_FX_BROKEN_SIBLING = """\
  - name: broken
    script: scripts/fx_fail.py
"""

_FX_PICK = """\
import json, sys
sys.stdin.read()
print(json.dumps({"command": "pytest", "args": {"paths": ["tests"]}}))
"""

_FX_EMIT = """\
import json, sys

deps = json.loads(sys.stdin.read()).get("dependencies", {})
run = deps.get("run", {})
try:
    done = json.loads(run.get("response") or "")
except json.JSONDecodeError:
    done = {}
if done.get("done"):
    content = "ran " + done["command"] + ": " + done["output"]
else:
    content = "run failed: " + str(run.get("error", ""))
print(json.dumps({"finish": True, "content": content}))
"""

_FX_FAIL = "import sys\nsys.exit(1)\n"

_ASK = "check the project"
NONCE = "0123456789ab"
_COMMAND = "pytest -q tests"


def _project(tmp_path: Path, *, broken_sibling: bool = False) -> Path:
    (tmp_path / "ensembles").mkdir()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    ensemble = _FX_ENSEMBLE + (_FX_BROKEN_SIBLING if broken_sibling else "")
    (tmp_path / "ensembles" / "fx.yaml").write_text(ensemble)
    (scripts / "fx_pick.py").write_text(_FX_PICK)
    (scripts / "fx_emit.py").write_text(_FX_EMIT)
    (scripts / "fx_fail.py").write_text(_FX_FAIL)
    return tmp_path


def _client(
    project: Path, monkeypatch: pytest.MonkeyPatch, ensemble: str = "fx"
) -> TestClient:
    def _caller() -> ServingEnsembleCaller:
        return ServingEnsembleCaller(project_dir=project, ensemble=ensemble)

    monkeypatch.setattr(
        v1_chat_completions, "get_serving_ensemble_caller", _caller, raising=False
    )
    return TestClient(create_app())


@pytest.fixture
def fx_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(_project(tmp_path), monkeypatch)


def _post(client: TestClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": messages,
            "tools": [_BASH_TOOL_DEF],
        },
    )
    assert resp.status_code == 200
    choice: dict[str, Any] = resp.json()["choices"][0]
    return choice


def _only_call(choice: dict[str, Any]) -> dict[str, Any]:
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 1
    call: dict[str, Any] = calls[0]
    return call


def _asked(call: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"role": "assistant", "content": None, "tool_calls": [call]}]


def _answer(call: dict[str, Any], output: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call["id"], "content": output}


def _edited(call: dict[str, Any], command: str) -> dict[str, Any]:
    function = dict(call["function"])
    function["arguments"] = json.dumps({"command": command})
    return {**call, "function": function}


def _first_call(client: TestClient, ask: str = _ASK) -> dict[str, Any]:
    return _only_call(_post(client, [{"role": "user", "content": ask}]))


class TestFirstRequest:
    def test_ends_in_one_tool_call_with_the_rendered_command(
        self, fx_client: TestClient
    ) -> None:
        choice = _post(fx_client, [{"role": "user", "content": _ASK}])
        call = _only_call(choice)
        assert choice["finish_reason"] == "tool_calls"
        assert call["id"].startswith("call_fx")
        assert call["function"]["name"] == "bash"
        assert json.loads(call["function"]["arguments"])["command"] == _COMMAND

    def test_a_first_request_sent_again_gets_a_new_nonce_and_so_a_new_id(
        self, fx_client: TestClient
    ) -> None:
        assert _first_call(fx_client)["id"] != _first_call(fx_client)["id"]

    def test_the_same_ask_twice_in_a_session_gives_different_ids(
        self, fx_client: TestClient
    ) -> None:
        first = _first_call(fx_client)
        history = [
            {"role": "user", "content": _ASK},
            *_asked(first),
            _answer(first, "3 passed in 0.1s"),
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": _ASK},
        ]
        second = _only_call(_post(fx_client, history))
        assert second["id"] != first["id"]


class TestSecondRequest:
    def test_the_tool_result_ends_the_turn_with_the_answer(
        self, fx_client: TestClient
    ) -> None:
        call = _first_call(fx_client)
        choice = _post(
            fx_client,
            [
                {"role": "user", "content": _ASK},
                *_asked(call),
                _answer(call, "3 passed in 0.1s"),
            ],
        )
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"] == f"ran {_COMMAND}: 3 passed in 0.1s"

    def test_a_dropped_tool_result_issues_the_same_call_again(
        self, fx_client: TestClient
    ) -> None:
        call = _first_call(fx_client)
        again = _only_call(
            _post(fx_client, [{"role": "user", "content": _ASK}, *_asked(call)])
        )
        assert again["id"] == call["id"]

    def test_an_edited_command_ends_the_turn_without_a_retry(
        self, fx_client: TestClient
    ) -> None:
        call = _first_call(fx_client)
        choice = _post(
            fx_client,
            [
                {"role": "user", "content": _ASK},
                *_asked(_edited(call, "pytest -q other")),
                _answer(call, "SECRET"),
            ],
        )
        assert choice["finish_reason"] == "stop"
        assert not choice["message"].get("tool_calls")
        assert "SECRET" not in choice["message"]["content"]
        assert "does not match" in choice["message"]["content"]

    def test_an_unanswered_call_before_a_new_message_is_ignored(
        self, fx_client: TestClient
    ) -> None:
        old = _first_call(fx_client)
        new = _only_call(
            _post(
                fx_client,
                [
                    {"role": "user", "content": _ASK},
                    *_asked(old),
                    {"role": "user", "content": "check it again, please"},
                ],
            )
        )
        assert new["id"] != old["id"]


_UNMATCHED = (
    "The client did not return the call the serve issued, so nothing was reported."
)


def _renamed(call: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {**call, "id": call_id}


class TestAnswerThatMatchesNothing:
    """Where the re-issue line is: a call whose result never arrived is asked
    again, same id. A tool result the ledger cannot match to an issued call
    ends the turn, whatever the call was named."""

    def _ends(self, choice: dict[str, Any]) -> None:
        assert choice["finish_reason"] == "stop"
        assert not choice["message"].get("tool_calls")
        assert choice["message"]["content"] == _UNMATCHED

    def test_a_client_that_renames_the_ids_ends_the_turn(
        self, fx_client: TestClient
    ) -> None:
        call = _renamed(_first_call(fx_client), "call_renamed1")
        choice = _post(
            fx_client,
            [
                {"role": "user", "content": _ASK},
                *_asked(call),
                _answer(call, "3 passed in 0.1s"),
            ],
        )
        self._ends(choice)

    def test_a_result_under_another_id_ends_the_turn(
        self, fx_client: TestClient
    ) -> None:
        call = _first_call(fx_client)
        choice = _post(
            fx_client,
            [
                {"role": "user", "content": _ASK},
                *_asked(call),
                _answer(_renamed(call, "call_other"), "3 passed in 0.1s"),
            ],
        )
        self._ends(choice)

    def test_a_result_that_came_before_its_call_ends_the_turn(
        self, fx_client: TestClient
    ) -> None:
        call = _first_call(fx_client)
        choice = _post(
            fx_client,
            [
                {"role": "user", "content": _ASK},
                _answer(call, "3 passed in 0.1s"),
                *_asked(call),
            ],
        )
        self._ends(choice)

    def test_a_dropped_result_is_still_asked_again(self, fx_client: TestClient) -> None:
        call = _first_call(fx_client)
        history = [{"role": "user", "content": _ASK}, *_asked(call)]
        assert _only_call(_post(fx_client, history))["id"] == call["id"]
        assert _only_call(_post(fx_client, history))["id"] == call["id"]

    def test_a_shifted_boundary_asks_once_more_and_never_reuses_the_old_result(
        self, fx_client: TestClient
    ) -> None:
        early = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": _ASK},
        ]
        old = _only_call(_post(fx_client, early))
        compacted = [
            {"role": "user", "content": _ASK},
            *_asked(old),
            _answer(old, "STALE 9 passed in 0.1s"),
        ]
        new = _only_call(_post(fx_client, compacted))
        assert new["id"] != old["id"]
        final = _post(
            fx_client, [*compacted, *_asked(new), _answer(new, "3 passed in 0.1s")]
        )
        assert final["message"]["content"] == f"ran {_COMMAND}: 3 passed in 0.1s"


_NO_RUN_TEXT = (
    "Refused: the serve found no tool it knows how to run commands with "
    "(it looks for bash, shell, terminal, Bash), so nothing was run."
)


class TestPendingCallFollowedByAResult:
    """A pending effect id the turn already issued, with a tool result after
    it, ends the turn. With two calls issued at once and the client answering
    only one, the other is pending behind a result: the turn ends with the
    unmatched text instead of asking again."""

    def test_a_pending_call_the_client_skipped_ends_the_turn(self) -> None:
        answered = "call_fx" + "a" * 24
        skipped = "call_fx" + "b" * 24
        turn = _messages(
            {"role": "user", "content": "run the tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(answered), _bash_call(skipped)),
            },
            {"role": "tool", "tool_call_id": answered, "content": "3 passed"},
        )
        result = {
            "status": "suspended",
            "pending": [{"id": skipped, "kind": "run", "command": _COMMAND}],
        }
        assert client_effects.outcome(result, {}, turn) == {
            "finish": True,
            "content": client_effects.UNMATCHED_TEXT,
        }

    def test_a_pending_call_with_no_result_after_it_is_asked_again(self) -> None:
        pending = "call_fx" + "c" * 24
        turn = _messages(
            {"role": "user", "content": "run the tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(pending),),
            },
        )
        result = {
            "status": "suspended",
            "pending": [{"id": pending, "kind": "run", "command": _COMMAND}],
        }
        outcome = client_effects.outcome(result, {}, turn)
        assert outcome["finish"] is False


class TestClientWithoutARunTool:
    def test_a_client_whose_command_tool_has_another_name_is_told_the_names(
        self, fx_client: TestClient
    ) -> None:
        tool = {"type": "function", "function": {"name": "run_terminal_cmd"}}
        response = fx_client.post(
            "/v1/chat/completions",
            json={
                "model": "ensemble-agent",
                "messages": [{"role": "user", "content": _ASK}],
                "tools": [tool],
            },
        )
        choice = response.json()["choices"][0]
        assert choice["message"]["content"] == _NO_RUN_TEXT

    def test_a_client_that_advertises_no_run_tool_is_not_sent_one(
        self, fx_client: TestClient
    ) -> None:
        response = fx_client.post(
            "/v1/chat/completions",
            json={
                "model": "ensemble-agent",
                "messages": [{"role": "user", "content": _ASK}],
                "tools": [_READ_TOOL_DEF],
            },
        )
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert not choice["message"].get("tool_calls")
        assert choice["message"]["content"] == _NO_RUN_TEXT

    def test_a_client_with_a_differently_named_shell_tool_gets_that_tool(self) -> None:
        pending = [{"id": "call_fx" + "9" * 24, "kind": "run", "command": "pytest -q"}]
        tools = [{"type": "function", "function": {"name": "terminal"}}]
        (chunk,) = client_effects.effect_chunks(pending, tools)
        assert chunk.tool_calls[0].name == "terminal"  # type: ignore[union-attr]

    def test_with_no_tools_advertised_the_fallback_name_stays(self) -> None:
        pending = [{"id": "call_fx" + "9" * 24, "kind": "run", "command": "pytest -q"}]
        (chunk,) = client_effects.effect_chunks(pending, [])
        assert chunk.tool_calls[0].name == "bash"  # type: ignore[union-attr]


class TestTurnRecords:
    def test_node_times_end_the_first_request_as_suspended(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(_project(tmp_path), monkeypatch)
        _first_call(client)
        rows = [
            json.loads(line)
            for line in (tmp_path / ".serve-trace" / "node-times.jsonl")
            .read_text()
            .splitlines()
        ]
        ends = [r for r in rows if r["event"] == "turn_end"]
        assert [r["status"] for r in ends] == ["suspended"]

    def test_the_turn_trace_marks_the_turn_suspended(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(_project(tmp_path), monkeypatch)
        call = _first_call(client)
        rows = [
            json.loads(line)
            for line in (tmp_path / ".serve-trace" / "turns.jsonl")
            .read_text()
            .splitlines()
        ]
        assert rows[-1]["status"] == "suspended"
        assert rows[-1]["pending"] == [call["id"]]


class TestSuspendedWithErrors:
    def test_the_pending_call_still_goes_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(_project(tmp_path, broken_sibling=True), monkeypatch)
        choice = _post(client, [{"role": "user", "content": _ASK}])
        assert choice["finish_reason"] == "tool_calls"
        assert _only_call(choice)["id"].startswith("call_fx")


def _messages(*items: dict[str, Any]) -> list[ChatMessage]:
    return [ChatMessage(**item) for item in items]


def _bash_call(call_id: str, command: str = _COMMAND) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "bash",
            "arguments": json.dumps({"command": command}),
        },
    }


class TestLegacyGrammar:
    def test_an_effect_run_never_enters_the_ran_block_grammar(self) -> None:
        messages = _messages(
            {"role": "user", "content": "run the tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call("call_fx" + "a" * 24),),
            },
            {"role": "tool", "tool_call_id": "call_fx" + "a" * 24, "content": "ok"},
        )
        assert "[ran" not in _render_context(messages)

    def test_a_legacy_run_still_renders_its_block(self) -> None:
        messages = _messages(
            {"role": "user", "content": "run the tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call("call_1a2b3c4d"),),
            },
            {"role": "tool", "tool_call_id": "call_1a2b3c4d", "content": "ok"},
        )
        assert "[ran pytest -q tests]" in _render_context(messages)

    def test_an_effect_result_continues_the_turn_whatever_the_arguments(self) -> None:
        call = _bash_call("call_fx" + "b" * 24)
        call["function"]["arguments"] = json.dumps({"cmd": "x"})
        messages = _messages(
            {"role": "user", "content": "run the tests"},
            {"role": "assistant", "content": None, "tool_calls": (call,)},
            {"role": "tool", "tool_call_id": call["id"], "content": "ok"},
        )
        assert _tool_result_ack(messages) is None


class TestOrphanResult:
    """A tool result with no assistant call to answer is never the reply."""

    def test_an_effect_result_with_no_call_is_not_echoed(self) -> None:
        messages = _messages(
            {"role": "user", "content": "run the tests"},
            {"role": "tool", "tool_call_id": "call_fx" + "f" * 24, "content": "RAW"},
        )
        assert _tool_result_ack(messages) == client_effects.UNMATCHED_TEXT

    def test_a_result_with_no_call_in_the_turn_is_not_echoed(self) -> None:
        messages = _messages(
            {"role": "user", "content": "run the tests"},
            {"role": "tool", "tool_call_id": "call_1a2b3c4d", "content": "RAW"},
        )
        assert _tool_result_ack(messages) == client_effects.UNMATCHED_TEXT

    def test_a_result_for_a_call_of_another_tool_is_still_echoed(self) -> None:
        other = {
            "id": "call_1a2b3c4d",
            "type": "function",
            "function": {"name": "todo", "arguments": json.dumps({"item": "x"})},
        }
        messages = _messages(
            {"role": "user", "content": "note it"},
            {"role": "assistant", "content": None, "tool_calls": (other,)},
            {"role": "tool", "tool_call_id": "call_1a2b3c4d", "content": "noted"},
        )
        assert _tool_result_ack(messages) == "noted"


class TestLedger:
    def test_a_long_result_keeps_its_tail_at_the_bound_main_used(self) -> None:
        assert client_effects.OUTPUT_CAP == _RUN_OUTPUT_CAP
        call_id = "call_fx" + "3" * 24
        long = "line of noise\n" * 5000 + "3 passed in 0.1s\n"
        messages = _messages(
            {"role": "user", "content": "one"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(call_id),),
            },
            {"role": "tool", "tool_call_id": call_id, "content": long},
        )
        result = (
            client_effects.build_context(messages, boundary=0, nonce=NONCE)
            .ledger[call_id]
            .result
        )
        assert len(result) <= _RUN_OUTPUT_CAP
        assert result.endswith("3 passed in 0.1s")
        assert result.startswith("line of noise\n")

    def test_a_short_result_is_kept_whole(self) -> None:
        call_id = "call_fx" + "4" * 24
        messages = _messages(
            {"role": "user", "content": "one"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(call_id),),
            },
            {"role": "tool", "tool_call_id": call_id, "content": "  ok\n"},
        )
        record = client_effects.build_context(messages, boundary=0, nonce=NONCE).ledger[
            call_id
        ]
        assert record.result == "  ok\n"

    def test_a_result_before_its_call_is_not_an_answer(self) -> None:
        call_id = "call_fx" + "1" * 24
        messages = _messages(
            {"role": "user", "content": "one"},
            {"role": "tool", "tool_call_id": call_id, "content": "early"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(call_id),),
            },
        )
        assert (
            client_effects.build_context(messages, boundary=0, nonce=NONCE).ledger == {}
        )

    def test_the_first_of_two_results_for_one_call_is_the_answer(self) -> None:
        call_id = "call_fx" + "2" * 24
        messages = _messages(
            {"role": "user", "content": "one"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(call_id),),
            },
            {"role": "tool", "tool_call_id": call_id, "content": "first"},
            {"role": "tool", "tool_call_id": call_id, "content": "second"},
        )
        record = client_effects.build_context(messages, boundary=0, nonce=NONCE).ledger[
            call_id
        ]
        assert record.result == "first"

    def test_only_calls_after_the_turn_boundary_are_answered(self) -> None:
        old_id = "call_fx" + "c" * 24
        messages = _messages(
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": None, "tool_calls": (_bash_call(old_id),)},
            {"role": "tool", "tool_call_id": old_id, "content": "old"},
            {"role": "user", "content": "two"},
        )
        context = client_effects.build_context(messages, boundary=3, nonce=NONCE)
        assert context.ledger == {}

    def test_the_record_carries_the_command_the_client_was_asked_to_run(self) -> None:
        call_id = "call_fx" + "d" * 24
        messages = _messages(
            {"role": "user", "content": "one"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(call_id, "pytest -q x"),),
            },
            {"role": "tool", "tool_call_id": call_id, "content": "out"},
        )
        record = client_effects.build_context(messages, boundary=0, nonce=NONCE).ledger[
            call_id
        ]
        assert (record.kind, record.args, record.result) == (
            "run",
            {"command": "pytest -q x"},
            "out",
        )

    def test_a_call_with_no_result_is_not_in_the_ledger(self) -> None:
        call_id = "call_fx" + "e" * 24
        messages = _messages(
            {"role": "user", "content": "one"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": (_bash_call(call_id),),
            },
        )
        assert (
            client_effects.build_context(messages, boundary=0, nonce=NONCE).ledger == {}
        )

    def test_two_identical_asks_have_different_salts(self) -> None:
        messages = _messages(
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "go"},
        )
        assert client_effects.turn_salt(messages, 0) != client_effects.turn_salt(
            messages, 2
        )

    def test_different_asks_have_different_salts(self) -> None:
        messages = _messages(
            {"role": "user", "content": "go"},
            {"role": "user", "content": "stop"},
        )
        assert client_effects.turn_salt(messages, 0) != client_effects.turn_salt(
            messages, 1
        )
