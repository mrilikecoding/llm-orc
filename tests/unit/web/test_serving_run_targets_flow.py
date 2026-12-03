"""A ruff ask's targets seat, through the real serving caller and run-command.

The real ``run-command`` shape runs under the real serving ensemble with a fake
client (a message list). The seat's model is a stub that counts its calls and
says what the test scripted. The seat is the memo's first consumer: a turn of
two requests asks the model once, and the turn ends on the first proposal.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.execution.ensemble_execution import EnsembleExecutor
from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from llm_orc.schemas.agent_config import AgentConfig
from tests.unit.core.execution.memo_helpers import Sampler
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_client,
    serving_project,
)
from tests.unit.web.test_serving_run_command_flow import (
    _ask,
    _command,
    _post,
)

_ASK = "run ruff check src/app.py"
_PICK = json.dumps({"paths": ["src/app.py"]})
_NONE = json.dumps({"paths": []})
_WHOLE = "Ran `ruff check .` (the whole project): all checks passed."
_NAMED = "Ran `ruff check src/app.py`: all checks passed."
_CLEAN = "All checks passed!\n"


class Scripted(Sampler):
    """A stub model that says ``replies`` in turn, then the last one again."""

    replies: list[str]

    def __init__(self, *replies: str) -> None:
        super().__init__()
        self.replies = list(replies)

    async def execute(
        self, config: AgentConfig, input_data: str
    ) -> tuple[str, Any, bool]:
        self.reply = self.replies[min(len(self.seen), len(self.replies) - 1)]
        return await super().execute(config, input_data)


@pytest.fixture
def seat() -> Iterator[Scripted]:
    stub = Scripted(_PICK)
    with patch.object(LlmAgentRunner, "execute", stub.execute):
        yield stub


def _history(task: str, call: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": task},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": _CLEAN},
    ]


def _seat_ends(project: Path) -> list[dict[str, Any]]:
    text = (project / ".serve-trace" / "node-times.jsonl").read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    return [r for r in rows if r["event"] == "end" and r["path"][-1:] == ["targets"]]


class TestTheSeatsProposalRidesTheTurn:
    def test_a_named_path_is_run_and_the_seat_is_asked_once(
        self,
        serving_client: TestClient,  # noqa: F811
        serving_project: Path,  # noqa: F811
        seat: Scripted,
    ) -> None:
        call = _ask(serving_client, _ASK)
        assert _command(call) == "ruff check src/app.py"
        final = _post(serving_client, _history(_ASK, call))
        assert final["finish_reason"] == "stop"
        assert final["message"]["content"] == _NAMED
        assert seat.calls == 1
        [(name, text)] = seat.seen
        assert name == "targets"
        assert _ASK in text
        assert "context" not in text
        hits = [r.get("memo_hit", False) for r in _seat_ends(serving_project)]
        assert hits == [False, True]

    def test_the_seat_input_is_the_select_block_and_the_same_on_every_request(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With the memo off the seat runs on both requests, so its two
        inputs can be compared. Each is exactly select's output, with none of
        the wrapper text a node without input_scope: dependencies is given."""
        monkeypatch.setattr(
            EnsembleExecutor, "attach_memo_context", lambda *_a, **_k: None
        )
        call = _ask(serving_client, _ASK)
        _post(serving_client, _history(_ASK, call))
        first, second = (text for _, text in seat.seen)
        assert first == second
        assert "Original Input" not in first
        assert first.endswith(
            json.dumps(
                {
                    "ok": True,
                    "command": "ruff_check",
                    "args": {"paths": []},
                    "ask_targets": True,
                    "ask": _ASK,
                }
            )
        )

    def test_a_different_proposal_on_the_second_request_does_not_change_the_turn(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
    ) -> None:
        seat.replies = [_PICK, "not json at all"]
        call = _ask(serving_client, _ASK)
        final = _post(serving_client, _history(_ASK, call))
        assert final["message"]["content"] == _NAMED
        assert seat.calls == 1

    def test_without_the_memo_the_second_proposal_ends_the_turn_elsewhere(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The guard can fail: with the memo off, request two samples again,
        gets the garbage, runs the whole project, and the client's answer to
        the first call no longer matches."""
        monkeypatch.setattr(
            EnsembleExecutor, "attach_memo_context", lambda *_a, **_k: None
        )
        seat.replies = [_PICK, "not json at all"]
        call = _ask(serving_client, _ASK)
        final = _post(serving_client, _history(_ASK, call))
        assert seat.calls == 2
        assert final["message"]["content"] != _NAMED


class TestWhatNeverReachesTheSeat:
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
                "Nothing was run: the ask names more than one command (pytest "
                "and ruff); one command at a time.",
            ),
        ],
    )
    def test_a_refused_ask_ends_with_its_refusal(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        task: str,
        reply: str,
    ) -> None:
        choice = _post(serving_client, [{"role": "user", "content": task}])
        assert choice["message"]["content"] == reply
        assert seat.calls == 0

    @pytest.mark.parametrize(
        "task",
        [
            "run the tests and ruff",
            "run ruff on src/ but not tests/",
            "run ruff on everything except lib/",
        ],
    )
    def test_an_ask_with_a_word_of_another_meaning_runs_the_whole_project(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        task: str,
    ) -> None:
        call = _ask(serving_client, task)
        assert _command(call) == "ruff check ."
        assert seat.calls == 0

    def test_a_pytest_ask_runs_as_before(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
    ) -> None:
        call = _ask(serving_client, "run test_calc.py")
        assert _command(call) == "pytest -q test_calc.py"
        final = _post(serving_client, _history("run test_calc.py", call))
        assert final["finish_reason"] == "stop"
        assert seat.calls == 0


class TestASeatThatDoesNotHelp:
    def test_a_failed_model_call_runs_the_whole_project_and_the_turn_ends(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
    ) -> None:
        seat.fail = True
        call = _ask(serving_client, _ASK)
        assert _command(call) == "ruff check ."
        final = _post(serving_client, _history(_ASK, call))
        assert final["finish_reason"] == "stop"
        assert final["message"]["content"] == _WHOLE
