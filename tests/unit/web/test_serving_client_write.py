"""The serving caller answers a ``client: write`` node through the client's
write tool, and never treats that scratch write as a deliverable."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.session.messages import ChatMessage
from llm_orc.web.serving import client_effects
from llm_orc.web.serving.chunks import ClientToolCall, ContentDelta
from llm_orc.web.serving.serving_ensemble_caller import (
    _recall_ledger,
    _render_context,
    _tool_result_ack,
    _write_count_this_turn,
    _wrote_content_this_turn,
    _wrote_path_this_turn,
)
from llm_orc.web.serving.turn_trace import emit_turn_trace
from tests.unit.web.test_serving_client_effects import _client
from tests.unit.web.test_serving_ensemble_endpoint import _WRITE_TOOL

CONTENT = '{"calc.py": "x = 1"}'
DIGEST = hashlib.sha256(CONTENT.encode()).hexdigest()
PATH = f".llm-orc-scratch/{DIGEST}.bundle"
EFFECT_ID = "call_fx" + "a" * 24
OTHER_EFFECT_ID = "call_fx" + "b" * 24
SUCCESS = "Wrote file successfully."
NONCE = "0123456789ab"
NO_WRITE_TOOL_TEXT = (
    "Refused: the serve found no tool it knows how to write files with "
    "(it looks for write, write_file, Write), so nothing was written."
)


def _messages(*items: dict[str, Any]) -> list[ChatMessage]:
    return [ChatMessage(**item) for item in items]


def _write_call(
    call_id: str, path: str = PATH, content: str = CONTENT, name: str = "write"
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps({"filePath": path, "content": content}),
        },
    }


def _assistant(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": calls}


def _result(call_id: str, text: str = SUCCESS) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _effect_turn() -> list[ChatMessage]:
    """An ask, then a scratch write the client confirmed."""
    return _messages(
        {"role": "user", "content": "check my change"},
        _assistant(_write_call(EFFECT_ID)),
        _result(EFFECT_ID),
    )


class TestLedger:
    def _ledger(self, *items: dict[str, Any]) -> dict[str, Any]:
        messages = _messages({"role": "user", "content": "go"}, *items)
        return client_effects.build_context(messages, 0, NONCE).ledger

    def test_a_write_is_recorded_with_its_path_and_the_digest_of_its_content(
        self,
    ) -> None:
        ledger = self._ledger(_assistant(_write_call(EFFECT_ID)), _result(EFFECT_ID))
        record = ledger[EFFECT_ID]
        assert (record.kind, record.args, record.result) == (
            "write",
            {"path": PATH, "sha256": DIGEST},
            SUCCESS,
        )

    @pytest.mark.parametrize("name", ["write", "write_file", "Write"])
    def test_each_candidate_name_is_a_write(self, name: str) -> None:
        call = _write_call(EFFECT_ID, name=name)
        ledger = self._ledger(_assistant(call), _result(EFFECT_ID))
        assert ledger[EFFECT_ID].kind == "write"

    @pytest.mark.parametrize("missing", ["filePath", "content"])
    def test_a_write_call_lacking_an_argument_is_unknown(self, missing: str) -> None:
        call = _write_call(EFFECT_ID)
        arguments = json.loads(call["function"]["arguments"])
        del arguments[missing]
        call["function"]["arguments"] = json.dumps(arguments)
        ledger = self._ledger(_assistant(call), _result(EFFECT_ID))
        assert (ledger[EFFECT_ID].kind, ledger[EFFECT_ID].args) == ("unknown", {})

    def test_a_lone_surrogate_in_the_content_makes_the_call_unknown(self) -> None:
        call = _write_call(EFFECT_ID)
        call["function"]["arguments"] = json.dumps(
            {"filePath": PATH, "content": "x\ud800"}
        )
        ledger = self._ledger(_assistant(call), _result(EFFECT_ID))
        assert (ledger[EFFECT_ID].kind, ledger[EFFECT_ID].args) == ("unknown", {})

    def test_a_run_is_recorded_as_before(self) -> None:
        call = {
            "id": EFFECT_ID,
            "type": "function",
            "function": {
                "name": "bash",
                "arguments": json.dumps({"command": "pytest -q"}),
            },
        }
        record = self._ledger(_assistant(call), _result(EFFECT_ID, "ok"))[EFFECT_ID]
        assert (record.kind, record.args) == ("run", {"command": "pytest -q"})


def _pending(**fields: Any) -> dict[str, Any]:
    return {
        "id": EFFECT_ID,
        "kind": "write",
        "path": PATH,
        "content": CONTENT,
        **fields,
    }


class TestEffectChunks:
    @staticmethod
    def _tool_names(*names: str) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": n}} for n in names]

    def test_a_write_becomes_a_tool_call_with_the_serves_own_argument_names(
        self,
    ) -> None:
        (chunk,) = client_effects.effect_chunks([_pending()], self._tool_names("write"))
        assert isinstance(chunk, ClientToolCall)
        (call,) = chunk.tool_calls
        assert (call.id, call.name) == (EFFECT_ID, "write")
        assert json.loads(call.arguments) == {"filePath": PATH, "content": CONTENT}

    @pytest.mark.parametrize("name", ["write_file", "Write"])
    def test_the_clients_own_candidate_name_is_used(self, name: str) -> None:
        (chunk,) = client_effects.effect_chunks([_pending()], self._tool_names(name))
        assert isinstance(chunk, ClientToolCall)
        assert chunk.tool_calls[0].name == name

    def test_with_no_tools_advertised_the_fallback_name_stays(self) -> None:
        (chunk,) = client_effects.effect_chunks([_pending()], [])
        assert isinstance(chunk, ClientToolCall)
        assert chunk.tool_calls[0].name == "write"

    def test_a_client_with_no_write_tool_is_told_so_not_sent_one(self) -> None:
        chunks = client_effects.effect_chunks(
            [_pending()], self._tool_names("bash", "read")
        )
        assert [type(c) for c in chunks][0] is ContentDelta
        assert chunks[0].content == NO_WRITE_TOOL_TEXT  # type: ignore[union-attr]
        assert not any(isinstance(c, ClientToolCall) for c in chunks)

    def test_a_run_for_a_client_with_only_a_write_tool_keeps_the_run_text(
        self,
    ) -> None:
        run = {"id": EFFECT_ID, "kind": "run", "command": "pytest -q"}
        chunks = client_effects.effect_chunks([run], self._tool_names("write"))
        assert chunks[0].content == client_effects.NO_RUN_TOOL_TEXT  # type: ignore[union-attr]

    @pytest.mark.parametrize("missing", ["path", "content"])
    def test_a_write_without_its_fields_is_not_sent(self, missing: str) -> None:
        pending = _pending()
        del pending[missing]
        chunks = client_effects.effect_chunks([pending], self._tool_names("write"))
        assert not any(isinstance(c, ClientToolCall) for c in chunks)

    def test_outcome_carries_the_pending_write_whole(self) -> None:
        result = {"status": "suspended", "pending": [_pending()]}
        assert client_effects.outcome(result, {}, []) == {
            "finish": False,
            "effects": [_pending()],
        }


class TestScratchWriteIsNotADeliverable:
    def test_a_confirmed_effect_write_does_not_end_the_turn(self) -> None:
        assert _tool_result_ack(_effect_turn()) is None

    def test_it_is_not_reported_as_wrote(self) -> None:
        messages = _messages(
            {"role": "user", "content": "check my change"},
            _assistant(_write_call(EFFECT_ID)),
            _result(EFFECT_ID),
            _assistant(_write_call("call_1a2b3c4d", "real.py", "x = 1")),
            _result("call_1a2b3c4d"),
        )
        ack = _tool_result_ack(messages)
        assert ack == "Wrote real.py."
        assert ".llm-orc-scratch" not in str(ack)

    def test_it_is_not_a_wrote_block_in_this_turns_context(self) -> None:
        rendered = _render_context(_effect_turn())
        assert "[wrote" not in rendered
        assert ".llm-orc-scratch" not in rendered
        assert CONTENT not in rendered

    def test_it_is_not_a_wrote_block_in_a_later_turns_context(self) -> None:
        messages = [
            *_effect_turn(),
            *_messages(
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "now something else"},
            ),
        ]
        rendered = _render_context(messages)
        assert "[wrote" not in rendered
        assert ".llm-orc-scratch" not in rendered

    def test_a_real_write_of_an_earlier_turn_still_renders_beside_it(self) -> None:
        messages = [
            *_effect_turn(),
            *_messages(
                _assistant(_write_call("call_1a2b3c4d", "real.py", "x = 1")),
                _result("call_1a2b3c4d"),
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "now change real.py"},
            ),
        ]
        rendered = _render_context(messages)
        assert "[wrote real.py]" in rendered
        assert ".llm-orc-scratch" not in rendered

    def test_it_does_not_count_as_this_turns_write(self) -> None:
        turn = _effect_turn()
        assert _write_count_this_turn(turn) == 0
        assert _wrote_path_this_turn(turn) == ""
        assert _wrote_content_this_turn(turn) == ""

    def test_a_real_write_beside_it_is_the_only_one_counted(self) -> None:
        messages = [
            *_effect_turn(),
            *_messages(
                _assistant(_write_call("call_1a2b3c4d", "real.py", "x = 1")),
                _result("call_1a2b3c4d"),
            ),
        ]
        assert _write_count_this_turn(messages) == 1
        assert _wrote_path_this_turn(messages) == "real.py"
        assert _wrote_content_this_turn(messages) == "x = 1"

    def test_it_is_not_the_asks_shipped_path_in_the_recall_ledger(self) -> None:
        messages = [*_effect_turn(), *_later_turn()]
        assert _recall_ledger(messages) == []

    def test_a_real_write_is_the_shipped_path_in_the_recall_ledger(self) -> None:
        messages = [
            *_messages(
                {"role": "user", "content": "build calc"},
                _assistant(_write_call(EFFECT_ID)),
                _result(EFFECT_ID),
                _assistant(_write_call("call_1a2b3c4d", "calc.py", "x = 1")),
                _result("call_1a2b3c4d"),
            ),
            *_later_turn(),
        ]
        (entry,) = _recall_ledger(messages)
        assert (entry["outcome"], entry["path"]) == ("shipped", "calc.py")


def _later_turn() -> list[ChatMessage]:
    return _messages(
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "what did you do?"},
    )


class TestUnmatchedAndOrphanWithWrites:
    def test_a_write_result_with_no_call_is_not_echoed(self) -> None:
        messages = _messages(
            {"role": "user", "content": "check my change"},
            _result(OTHER_EFFECT_ID, "RAW"),
        )
        assert _tool_result_ack(messages) == client_effects.UNMATCHED_TEXT

    def test_a_write_effect_result_is_never_passed_on_as_the_reply(self) -> None:
        turn = _effect_turn()[1:]
        assert client_effects.orphan_text(turn[-1], turn) == (
            client_effects.UNMATCHED_TEXT
        )

    def test_a_result_for_another_tool_still_follows_a_call_beside_a_write(
        self,
    ) -> None:
        other = {
            "id": "call_1a2b3c4d",
            "type": "function",
            "function": {"name": "todo", "arguments": json.dumps({"item": "x"})},
        }
        turn = _messages(
            _assistant(_write_call(EFFECT_ID), other),
            _result("call_1a2b3c4d", "noted"),
        )
        assert client_effects.orphan_text(turn[-1], turn) is None

    def test_a_pending_write_the_client_skipped_ends_the_turn(self) -> None:
        turn = _messages(
            {"role": "user", "content": "go"},
            _assistant(_write_call(EFFECT_ID), _write_call(OTHER_EFFECT_ID, "p", "c")),
            _result(EFFECT_ID),
        )
        result = {"status": "suspended", "pending": [_pending(id=OTHER_EFFECT_ID)]}
        assert client_effects.outcome(result, {}, turn[1:]) == {
            "finish": True,
            "content": client_effects.UNMATCHED_TEXT,
        }

    def test_a_pending_write_with_no_result_after_it_is_asked_again(self) -> None:
        turn = _messages(
            {"role": "user", "content": "go"}, _assistant(_write_call(EFFECT_ID))
        )
        result = {"status": "suspended", "pending": [_pending()]}
        assert client_effects.outcome(result, {}, turn[1:])["finish"] is False

    def test_a_write_result_that_came_before_its_call_ends_the_turn(self) -> None:
        turn = _messages(
            {"role": "user", "content": "go"},
            _result(EFFECT_ID),
            _assistant(_write_call(EFFECT_ID)),
        )
        result = {"status": "suspended", "pending": [_pending()]}
        assert client_effects.outcome(result, {}, turn[1:]) == {
            "finish": True,
            "content": client_effects.UNMATCHED_TEXT,
        }


class TestTheTraceKeepsNoContent:
    def test_the_turn_trace_lists_the_id_only(self, tmp_path: Path) -> None:
        result = {
            "ensemble": "fx",
            "status": "suspended",
            "results": {},
            "pending": [_pending()],
        }
        trace = emit_turn_trace("fx", result, tmp_path, 0, "turn-1")
        assert trace["pending"] == [EFFECT_ID]
        written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
        assert CONTENT not in written
        assert EFFECT_ID in written


_WRITE_ENSEMBLE = """\
name: fxw
description: pick a bundle, ask the client to write it, report the answer
agents:
  - name: pick
    script: scripts/fxw_pick.py
  - name: send
    client: write
    path: "${pick.path}"
    content: "${pick.content}"
    depends_on: [pick]
  - name: emit
    script: scripts/fxw_emit.py
    depends_on: [send]
    on_dependency_failure: run
"""

_WRITE_PICK = f"""\
import json, sys
sys.stdin.read()
print(json.dumps({{"path": {PATH!r}, "content": {CONTENT!r}}}))
"""

_WRITE_EMIT = """\
import json, sys

deps = json.loads(sys.stdin.read()).get("dependencies", {})
send = deps.get("send", {})
try:
    done = json.loads(send.get("response") or "")
except json.JSONDecodeError:
    done = {}
if done.get("done"):
    content = "sent: " + done["output"]
else:
    content = "send failed: " + str(send.get("error", ""))
print(json.dumps({"finish": True, "content": content}))
"""


@pytest.fixture
def write_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    (tmp_path / "ensembles").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "ensembles" / "fxw.yaml").write_text(_WRITE_ENSEMBLE)
    (tmp_path / "scripts" / "fxw_pick.py").write_text(_WRITE_PICK)
    (tmp_path / "scripts" / "fxw_emit.py").write_text(_WRITE_EMIT)
    return _client(tmp_path, monkeypatch, "fxw")


def _post(client: TestClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "ensemble-agent", "messages": messages, "tools": [_WRITE_TOOL]},
    )
    assert resp.status_code == 200
    choice: dict[str, Any] = resp.json()["choices"][0]
    return choice


class TestThroughTheEndpoint:
    def test_the_first_request_ends_in_a_write_call_with_the_bundle(
        self, write_client: TestClient
    ) -> None:
        choice = _post(write_client, [{"role": "user", "content": "check"}])
        (call,) = choice["message"]["tool_calls"]
        assert choice["finish_reason"] == "tool_calls"
        assert call["id"].startswith("call_fx")
        assert call["function"]["name"] == "write"
        assert json.loads(call["function"]["arguments"]) == {
            "filePath": PATH,
            "content": CONTENT,
        }

    def test_the_clients_answer_resumes_the_turn_with_the_node_done(
        self, write_client: TestClient
    ) -> None:
        ask = {"role": "user", "content": "check"}
        (call,) = _post(write_client, [ask])["message"]["tool_calls"]
        asked = {"role": "assistant", "content": None, "tool_calls": [call]}
        final = _post(write_client, [ask, asked, _result(call["id"], "stored")])
        assert final["finish_reason"] == "stop"
        assert final["message"]["content"] == "sent: stored"

    def test_a_changed_digest_in_the_echoed_call_is_refused(
        self, write_client: TestClient
    ) -> None:
        ask = {"role": "user", "content": "check"}
        (call,) = _post(write_client, [ask])["message"]["tool_calls"]
        edited = json.loads(call["function"]["arguments"])
        edited["content"] += " "
        call["function"]["arguments"] = json.dumps(edited)
        asked = {"role": "assistant", "content": None, "tool_calls": [call]}
        final = _post(write_client, [ask, asked, _result(call["id"], "SECRET")])
        assert "SECRET" not in final["message"]["content"]
        assert "does not match" in final["message"]["content"]
