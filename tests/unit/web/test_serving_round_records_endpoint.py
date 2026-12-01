"""The serve's record keeps every gated round; the wire and the carry do not move.

The real ``build-gated`` chain runs over HTTP (the harness of the companion
chain tests). The record is read from the serve's state directory. Wire and
carry are compared against the same turn run with the recorder switched off,
which is what ``main`` does.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.execution.loop_records import LoopRecorder
from llm_orc.web.api import v1_chat_completions
from llm_orc.web.server import create_app
from llm_orc.web.serving.serving_ensemble_caller import ServingEnsembleCaller
from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    CODE_ONLY,
    NEW_TESTS,
    STORAGE,
    STORAGE_NEW,
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_project,
)

_FILES = {"todo/storage.py": STORAGE}
_FIRST_CODE = "def remove(self, todo_id):\n    return None\n"
_CALL_ID = re.compile(r"call_[0-9a-f]+")


def _record(state: Path) -> dict[str, Any]:
    paths = sorted((state / "artifacts" / "serving").glob("*/execution.json"))
    # a build turn takes several passes (glob, reads); the last is the one
    # that built, and each pass that built left its own record
    kept = [json.loads(p.read_text()) for p in paths]
    with_loops = [r for r in kept if r.get("loop_iterations")]
    assert with_loops, [list(r) for r in kept]
    last: dict[str, Any] = with_loops[-1]
    return last


def _round(record: dict[str, Any], iteration: int) -> dict[str, Any]:
    entry = next(e for e in record["loop_iterations"] if e["iteration"] == iteration)
    assert entry["loop"] == ["seat", "round"]
    nodes = entry["results"]["dispatch"]["results"]
    # candidate (the code-first round's) answers plain code, not JSON
    return {
        n: json.loads(v["response"])
        for n, v in nodes.items()
        if "response" in v and n != "candidate"
    }


def test_a_refused_two_round_build_keeps_both_rounds_in_the_serves_record(
    chain: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(state))
    # the code never gets the new method: both rounds' tests fail
    client = Client(chain(code=STORAGE), _FILES)

    final = client.ask(CODE_ONLY)

    assert "Another round needed" in str(
        final["content"]
    ) or "nothing was written" in str(final["content"])
    record = _record(state)
    assert [e["iteration"] for e in record["loop_iterations"]] == [1, 2]
    for iteration in (1, 2):
        nodes = _round(record, iteration)
        assert nodes["executor"]["tests"] == NEW_TESTS.strip()
        assert "class TodoStore" in nodes["executor"]["code"]
        assert nodes["executor"]["tests_pass"] is False
        assert nodes["executor"]["report"]
        assert nodes["accept_gate"]["accept"] is False
        assert nodes["accept_gate"]["reason"]
    # round 1 also keeps what the test-writer wrote, as it wrote it
    first = record["loop_iterations"][0]["results"]["dispatch"]["results"]
    raw = first["test_writer"]["results"]["test_writer"]["response"]
    assert "def test_remove_missing_raises" in raw


def test_an_accepted_retry_keeps_the_failed_round_and_the_accepted_one(
    chain: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(state))
    client = Client(chain(first_code=STORAGE), _FILES)

    client.ask(CODE_ONLY)

    record = _record(state)
    first, second = _round(record, 1), _round(record, 2)
    assert first["accept_gate"]["accept"] is False
    assert second["accept_gate"]["accept"] is True
    assert first["executor"]["tests"] == second["executor"]["tests"]
    assert "def remove" not in first["executor"]["code"]
    assert "def remove" in second["executor"]["code"]


def _turn(
    project: Path, state: Path, monkeypatch: pytest.MonkeyPatch, recording: bool
) -> tuple[Client, list[dict[str, Any]]]:
    """One build turn over a copy of ``project``; returns the client and the
    responses of the build seat's loops (as the run returned them)."""
    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(state))
    if not recording:
        monkeypatch.setattr(LoopRecorder, "record", lambda *_a, **_k: None)

    def _caller() -> ServingEnsembleCaller:
        return ServingEnsembleCaller(project_dir=project, ensemble="serving")

    monkeypatch.setattr(
        v1_chat_completions, "get_serving_ensemble_caller", _caller, raising=False
    )
    client = Client(TestClient(create_app()), _FILES)
    client.ask(CODE_ONLY)
    records = sorted((state / "artifacts" / "serving").glob("*/execution.json"))
    seat_runs = [
        json.loads(json.loads(p.read_text())["results"]["seat"]["response"])
        for p in records
        if "seat" in json.loads(p.read_text())["results"]
    ]
    loops = [
        json.loads(run["results"]["round"]["response"])
        for run in seat_runs
        if "round" in run["results"]
    ]
    return client, loops


def _wire(client: Client) -> str:
    """Everything the client saw, with the per-call random ids normalised."""
    seen = json.dumps([client.batches, client.messages, client.last], sort_keys=True)
    return _CALL_ID.sub("call_ID", seen)


def test_the_wire_and_the_loops_response_are_identical_with_the_record_off(
    chain: Any,  # noqa: F811
    serving_project: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain(first_code=_FIRST_CODE)  # installs the chain into serving_project
    twin = tmp_path / "twin"
    shutil.copytree(serving_project, twin)  # before any seat has run

    on_client, on_loop = _turn(serving_project, tmp_path / "on", monkeypatch, True)
    off_client, off_loop = _turn(twin, tmp_path / "off", monkeypatch, False)

    assert _wire(on_client) == _wire(off_client)
    assert [loop["iterations"] for loop in on_loop] == [2] * len(on_loop) >= [2]
    # the loop's response (the output the carry came from) is byte-identical,
    # and has only the four keys it has on main
    assert json.dumps(on_loop, sort_keys=True) == json.dumps(off_loop, sort_keys=True)
    for loop in on_loop:
        assert set(loop) == {"output", "iterations", "terminated", "has_errors"}
    assert NEW_TESTS not in _wire(on_client).replace("\\n", "\n")
    assert STORAGE_NEW not in _wire(on_client)
