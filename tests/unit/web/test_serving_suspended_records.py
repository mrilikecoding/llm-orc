"""A turn that waits on the client keeps what the shape's nodes returned.

The real ``run-command`` shape runs under the real serving ensemble with a fake
client (a message list) and a stub for the targets seat. The serve's execution
record for each request is read from its state directory: on the request that
suspends, the seat node holds the child run's node results, as it does on the
request that completes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_client,
    serving_project,
)
from tests.unit.web.test_serving_run_command_flow import _ask, _command, _post
from tests.unit.web.test_serving_run_targets_flow import (
    _ASK,
    _CLEAN,
    Scripted,
    _history,
)

_STRAY = json.dumps({"paths": ["lib/other.py"]})


@pytest.fixture
def seat() -> Iterator[Scripted]:
    stub = Scripted(_STRAY)
    with patch.object(LlmAgentRunner, "execute", stub.execute):
        yield stub


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(path))
    return path


def _records(state: Path) -> list[dict[str, Any]]:
    """The execution records, oldest first, that ran the run-command seat."""
    root = state / "artifacts" / "serving"
    # ``latest`` links to the newest run, so it is left out
    paths = sorted(p for p in root.glob("2*/execution.json"))
    kept = [json.loads(p.read_text()) for p in paths]
    return [r for r in kept if "seat" in r.get("results", {})]


def _child(record: dict[str, Any]) -> dict[str, Any]:
    child: dict[str, Any] = json.loads(record["results"]["seat"]["response"])
    return child


class TestTheSuspendingRequest:
    def test_the_record_holds_what_the_seat_and_resolve_returned(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        state: Path,
    ) -> None:
        _ask(serving_client, _ASK)
        [first] = _records(state)
        assert first["results"]["seat"]["status"] == "suspended"
        nodes = _child(first)["results"]
        assert json.loads(nodes["select"]["response"])["command"] == "ruff_check"
        assert nodes["targets"]["status"] == "success"
        assert nodes["targets"]["response"] == _STRAY
        resolved = json.loads(nodes["resolve"]["response"])
        assert resolved["rejected"] != ""
        assert resolved["args"] == {"paths": []}
        assert nodes["run"]["status"] == "suspended"
        assert nodes["verdict"]["status"] == "suspended"

    def test_the_model_nodes_usage_is_in_the_kept_child(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        state: Path,
    ) -> None:
        _ask(serving_client, _ASK)
        [first] = _records(state)
        usage = _child(first)["metadata"]["usage"]["agents"]
        assert usage["targets"]["prompt_eval_count"] == 123

    def test_the_client_still_gets_the_whole_project_call(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
    ) -> None:
        call = _ask(serving_client, _ASK)
        assert _command(call) == "ruff check ."
        assert call["id"].startswith("call_fx")


class TestTheCompletingRequest:
    def test_the_record_holds_every_node_and_the_replayed_seat(
        self,
        serving_client: TestClient,  # noqa: F811
        seat: Scripted,
        state: Path,
    ) -> None:
        call = _ask(serving_client, _ASK)
        final = _post(serving_client, _history(_ASK, call))
        assert final["finish_reason"] == "stop"
        assert seat.calls == 1
        first, second = _records(state)
        assert second["results"]["seat"]["status"] == "success"
        nodes = _child(second)["results"]
        assert list(nodes) == ["select", "targets", "resolve", "run", "verdict"]
        assert nodes["targets"]["response"] == _STRAY
        assert nodes["run"]["status"] == "success"
        assert json.loads(nodes["run"]["response"])["output"] == _CLEAN
        # the nodes the first request answered return the same on the second
        first_nodes = _child(first)["results"]
        for name in ("select", "targets", "resolve"):
            assert nodes[name]["response"] == first_nodes[name]["response"]
