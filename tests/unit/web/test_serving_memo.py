"""The serve's memo and turn nonce, through the real serving caller.

A test-only ensemble puts a sampled model node (ask -> seat) upstream of a
``client: run`` node. Every model call goes to a stub that returns a different
value each time and counts its calls. The fake client is a message list.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.execution.effects import ID_PREFIX, NONCE_LENGTH, nonce_of
from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from llm_orc.web.api import v1_chat_completions
from llm_orc.web.server import create_app
from llm_orc.web.serving import client_effects
from llm_orc.web.serving.serving_ensemble_caller import ServingEnsembleCaller
from tests.unit.core.execution.memo_helpers import Sampler
from tests.unit.web.test_serving_client_effects import (
    _ASK,
    _FX_FAIL,
    _FX_PICK,
    _answer,
    _asked,
    _first_call,
    _only_call,
    _post,
)

_ENSEMBLE = """\
name: fxm
description: a sampled model node upstream of a client effect
agents:
  - name: ask
    script: scripts/fxm_ask.py
  - name: seat
    model_profile: seat-profile
    system_prompt: answer
    depends_on: [ask]
    input_scope: dependencies
  - name: pick
    script: scripts/fx_pick.py
    depends_on: [seat]
  - name: run
    client: run
    command: "${pick.command}"
    args: "${pick.args}"
    depends_on: [pick]
  - name: emit
    script: scripts/fxm_emit.py
    depends_on: [run, seat]
    on_dependency_failure: run
"""

_PLAIN = """\
name: plain
description: a sampled model node and no client node
agents:
  - name: ask
    script: scripts/fxm_ask.py
  - name: seat
    model_profile: seat-profile
    system_prompt: answer
    depends_on: [ask]
    input_scope: dependencies
  - name: emit
    script: scripts/fxm_plain_emit.py
    depends_on: [seat]
"""

# the ask alone: the same on every request of the turn
_ASK_SCRIPT = "print('the ask')\n"

_EMIT = """\
import json, sys

deps = json.loads(sys.stdin.read()).get("dependencies", {})
seat = deps.get("seat", {}).get("response", "")
run = deps.get("run", {})
try:
    done = json.loads(run.get("response") or "")
except json.JSONDecodeError:
    done = {}
output = done.get("output") or "run failed: " + str(run.get("error", ""))
print(json.dumps({"finish": True, "content": seat + " / " + output}))
"""

_PLAIN_EMIT = """\
import json, sys

deps = json.loads(sys.stdin.read()).get("dependencies", {})
print(json.dumps({"finish": True, "content": deps["seat"]["response"]}))
"""

# Round 0 has no read block in its context, so the gate is shut and emit asks
# for a self read; round 1 sees the block, opens the gate and reaches the
# client call. The model node reads the same text in both rounds.
_ROUNDS = """\
name: rounds
description: a self read, then a client call, over one sampled model node
agents:
  - name: ask
    script: scripts/fxm_ask.py
  - name: seat
    model_profile: seat-profile
    system_prompt: answer
    depends_on: [ask]
    input_scope: dependencies
  - name: gate
    script: scripts/fxm_gate.py
  - name: pick
    script: scripts/fx_pick.py
    depends_on: [seat, gate]
  - name: run
    client: run
    command: "${pick.command}"
    args: "${pick.args}"
    depends_on: [pick]
    when: ${gate.ready}
  - name: emit
    script: scripts/fxm_rounds_emit.py
    depends_on: [gate, seat, run]
    on_dependency_failure: run
"""

_LABEL = "scripts/agentic_serving/helper.py"

_GATE = f"""\
import json, sys

print(json.dumps({{"ready": "[read {_LABEL}]" in sys.stdin.read()}}))
"""

_ROUNDS_EMIT = f"""\
import json, sys

deps = json.loads(sys.stdin.read()).get("dependencies", {{}})
if not json.loads(deps["gate"]["response"])["ready"]:
    print(json.dumps({{"finish": False, "self_reads": ["{_LABEL}"]}}))
else:
    run = json.loads(deps["run"]["response"])
    seat = deps["seat"]["response"]
    print(json.dumps({{"finish": True, "content": seat + " / " + run["output"]}}))
"""

_UNMATCHED = client_effects.UNMATCHED_TEXT


def _project(tmp_path: Path) -> Path:
    (tmp_path / "ensembles").mkdir()
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    (tmp_path / "ensembles" / "fxm.yaml").write_text(_ENSEMBLE)
    (tmp_path / "ensembles" / "plain.yaml").write_text(_PLAIN)
    (tmp_path / "ensembles" / "rounds.yaml").write_text(_ROUNDS)
    helper = tmp_path / "scripts" / "agentic_serving"
    helper.mkdir(parents=True)
    (helper / "helper.py").write_text("print('a serve-owned script')\n")
    (tmp_path / "scripts" / "fxm_gate.py").write_text(_GATE)
    (tmp_path / "scripts" / "fxm_rounds_emit.py").write_text(_ROUNDS_EMIT)
    (scripts / "fxm_ask.py").write_text(_ASK_SCRIPT)
    (scripts / "fxm_emit.py").write_text(_EMIT)
    (scripts / "fxm_plain_emit.py").write_text(_PLAIN_EMIT)
    (scripts / "fx_pick.py").write_text(_FX_PICK)
    (scripts / "fx_fail.py").write_text(_FX_FAIL)
    return tmp_path


def _client_for(
    project: Path, monkeypatch: pytest.MonkeyPatch, ensemble: str = "fxm"
) -> TestClient:
    def _caller() -> ServingEnsembleCaller:
        return ServingEnsembleCaller(project_dir=project, ensemble=ensemble)

    monkeypatch.setattr(
        v1_chat_completions, "get_serving_ensemble_caller", _caller, raising=False
    )
    return TestClient(create_app())


@pytest.fixture
def sampler() -> Iterator[Sampler]:
    stub = Sampler()
    with patch.object(LlmAgentRunner, "execute", stub.execute):
        yield stub


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return _project(tmp_path)


@pytest.fixture
def client(project: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client_for(project, monkeypatch)


def _history(call: dict[str, Any], output: str = "3 passed") -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": _ASK},
        *_asked(call),
        _answer(call, output),
    ]


def _entries(project: Path) -> list[Path]:
    return sorted((project / "memo").glob("*.json"))


def _with_nonce(call: dict[str, Any], nonce: str) -> dict[str, Any]:
    """``call`` with another nonce in its id, as a client could not make one."""
    call_id = call["id"]
    start = len(ID_PREFIX)
    return {**call, "id": call_id[:start] + nonce + call_id[start + NONCE_LENGTH :]}


class TestTheNonceCarriesTheTurn:
    def test_the_second_request_reads_the_nonce_and_answers_from_the_memo(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        assert nonce_of(call["id"]) is not None
        assert sampler.calls == 1
        final = _post(client, _history(call))
        assert sampler.calls == 1
        assert final["finish_reason"] == "stop"
        assert final["message"]["content"] == "sample-1 / 3 passed"

    def test_a_new_conversation_with_the_same_ask_draws_a_new_nonce(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        first = _first_call(client)
        _post(client, _history(first))
        second = _first_call(client)
        assert nonce_of(second["id"]) != nonce_of(first["id"])
        final = _post(client, _history(second))
        assert sampler.calls == 2
        assert final["message"]["content"] == "sample-2 / 3 passed"

    def test_the_first_request_sent_again_draws_a_new_nonce_and_runs_again(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        first = _first_call(client)
        again = _first_call(client)
        assert nonce_of(again["id"]) != nonce_of(first["id"])
        assert sampler.calls == 2

    def test_a_previous_turns_ids_are_not_read_by_the_next_turn(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        first = _first_call(client)
        history = [
            *_history(first),
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": _ASK},
        ]
        second = _only_call(_post(client, history))
        assert nonce_of(second["id"]) != nonce_of(first["id"])
        assert sampler.calls == 2


class TestAnUnreadableTurnEndsHonestly:
    """Nothing is guessed: the turn ends with the text an unmatched answer
    gets, and no model node runs and no call goes out."""

    def _ends(self, choice: dict[str, Any], sampler: Sampler, ran: int) -> None:
        assert choice["finish_reason"] == "stop"
        assert not choice["message"].get("tool_calls")
        assert choice["message"]["content"] == _UNMATCHED
        assert sampler.calls == ran

    def test_two_nonces_in_one_turn(self, client: TestClient, sampler: Sampler) -> None:
        call = _first_call(client)
        other = _with_nonce(call, "f" * NONCE_LENGTH)
        history = [*_history(call), *_asked(other)]
        self._ends(_post(client, history), sampler, ran=1)

    @pytest.mark.parametrize(
        "bad_id",
        [ID_PREFIX + "a" * 24, ID_PREFIX + "z" * 32, ID_PREFIX + "a" * 40],
    )
    def test_a_malformed_effect_id(
        self, client: TestClient, sampler: Sampler, bad_id: str
    ) -> None:
        call = {**_first_call(client), "id": bad_id}
        history = [{"role": "user", "content": _ASK}, *_asked(call)]
        self._ends(_post(client, history), sampler, ran=1)

    def test_a_malformed_id_beside_a_good_one(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        bad = {**call, "id": ID_PREFIX + "a" * 24}
        history = [*_history(call), *_asked(bad)]
        self._ends(_post(client, history), sampler, ran=1)

    def test_nothing_is_stored_for_the_unreadable_turn(
        self, client: TestClient, project: Path, sampler: Sampler
    ) -> None:
        call = {**_first_call(client), "id": ID_PREFIX + "a" * 24}
        before = _entries(project)
        _post(client, [{"role": "user", "content": _ASK}, *_asked(call)])
        assert _entries(project) == before


class TestAnswerThatMatchesNothingStillEnds:
    def test_a_result_under_a_renamed_id_ends_the_turn(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        renamed = {**call, "id": "call_renamed1"}
        choice = _post(client, _history(renamed))
        assert choice["message"]["content"] == _UNMATCHED

    def test_an_edited_echo_ends_the_turn_without_the_output(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        function = {
            **call["function"],
            "arguments": json.dumps({"command": "pytest -q other"}),
        }
        choice = _post(
            client,
            [
                {"role": "user", "content": _ASK},
                *_asked({**call, "function": function}),
                _answer(call, "SECRET"),
            ],
        )
        assert "SECRET" not in choice["message"]["content"]
        assert "does not match" in choice["message"]["content"]

    def test_a_result_with_no_call_ends_the_turn(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        choice = _post(
            client,
            [{"role": "user", "content": _ASK}, _answer(call, "RAW")],
        )
        assert choice["message"]["content"] == _UNMATCHED


class TestATurnWithNoClientNode:
    def test_the_run_answers_as_before_and_leaves_one_entry_per_model_node(
        self,
        project: Path,
        monkeypatch: pytest.MonkeyPatch,
        sampler: Sampler,
    ) -> None:
        client = _client_for(project, monkeypatch, ensemble="plain")
        choice = _post(client, [{"role": "user", "content": _ASK}])
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"] == "sample-1"
        assert len(_entries(project)) == 1

    def test_the_same_ask_sent_again_samples_again(
        self,
        project: Path,
        monkeypatch: pytest.MonkeyPatch,
        sampler: Sampler,
    ) -> None:
        client = _client_for(project, monkeypatch, ensemble="plain")
        _post(client, [{"role": "user", "content": _ASK}])
        choice = _post(client, [{"role": "user", "content": _ASK}])
        assert choice["message"]["content"] == "sample-2"


class TestPruneAtStartup:
    def test_prune_runs_once_when_the_app_starts_and_not_per_request(
        self,
        project: Path,
        monkeypatch: pytest.MonkeyPatch,
        sampler: Sampler,
    ) -> None:
        pruned: list[Path] = []
        monkeypatch.setattr(
            v1_chat_completions, "prune", lambda directory: pruned.append(directory)
        )
        _client_for(project, monkeypatch)
        with TestClient(create_app()) as client:
            assert len(pruned) == 1
            assert pruned[0].name == "memo"
            _post(client, [{"role": "user", "content": _ASK}])
            _post(client, [{"role": "user", "content": _ASK}])
            assert len(pruned) == 1


class TestMemoHitInNodeTimes:
    def _rows(self, project: Path) -> list[dict[str, Any]]:
        text = (project / ".serve-trace" / "node-times.jsonl").read_text()
        return [json.loads(line) for line in text.splitlines()]

    def test_a_hit_shows_in_the_row_of_the_node_that_was_replayed(
        self, client: TestClient, project: Path, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        _post(client, _history(call))
        seat_ends = [
            r
            for r in self._rows(project)
            if r["event"] == "end" and r["path"] == ["seat"]
        ]
        assert [r.get("memo_hit", False) for r in seat_ends] == [False, True]


class TestOneMemoDirectory:
    """The directory the run writes to and the one startup prunes are one
    place, whatever the caller's trace root is."""

    def test_the_caller_and_the_startup_prune_use_the_same_directory(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ConfigurationManager, "serving_root", lambda _self: project)
        monkeypatch.setenv("LLM_ORC_STATE_DIR", str(tmp_path / "state"))
        monkeypatch.setattr(v1_chat_completions, "_SHARED_CALLERS", {})
        pruned: list[Path] = []
        monkeypatch.setattr(
            v1_chat_completions, "prune", lambda directory: pruned.append(directory)
        )
        caller = v1_chat_completions.get_serving_ensemble_caller()
        v1_chat_completions.prune_memo()
        assert pruned == [tmp_path / "state" / "memo"]
        assert caller._memo_root == pruned[0]

    def test_entries_go_to_the_memo_directory_not_beside_the_trace_root(
        self,
        project: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        sampler: Sampler,
    ) -> None:
        memo = tmp_path / "elsewhere" / "memo"

        def _caller() -> ServingEnsembleCaller:
            return ServingEnsembleCaller(
                project_dir=project,
                ensemble="plain",
                trace_root=tmp_path / "trace" / ".serve-trace",
                memo_root=memo,
            )

        monkeypatch.setattr(
            v1_chat_completions, "get_serving_ensemble_caller", _caller, raising=False
        )
        _post(TestClient(create_app()), [{"role": "user", "content": _ASK}])
        assert len(list(memo.glob("*.json"))) == 1
        assert not (tmp_path / "trace" / "memo").exists()


class TestSelfReadRounds:
    """Rounds of one request are separate runs of the ensemble, not replays of
    each other: a node that reads the same text in two rounds is sampled in
    both. A later request of the turn replays each round from its own entry."""

    @pytest.fixture
    def rounds(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        return _client_for(project, monkeypatch, ensemble="rounds")

    def test_a_node_with_the_same_input_is_sampled_again_in_the_next_round(
        self, rounds: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(rounds)
        assert nonce_of(call["id"]) is not None
        assert [text for _, text in sampler.seen] == [sampler.seen[0][1]] * 2
        assert sampler.calls == 2

    def test_a_later_request_replays_every_round_from_the_memo(
        self, rounds: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(rounds)
        final = _post(rounds, _history(call))
        assert sampler.calls == 2
        # the call went out from round 1, so the answer is round 1's sample
        assert final["message"]["content"] == "sample-2 / 3 passed"


class TestTheNonceIsReadFromAssistantCallsOnly:
    def test_a_result_with_an_effect_id_nobody_issued_is_not_a_nonce_source(
        self, client: TestClient, sampler: Sampler
    ) -> None:
        call = _first_call(client)
        stray = _with_nonce(call, "f" * NONCE_LENGTH)
        history = [
            {"role": "user", "content": _ASK},
            *_asked(call),
            _answer(stray, "STRAY"),
            _answer(call, "3 passed"),
        ]
        final = _post(client, history)
        assert final["message"]["content"] == "sample-1 / 3 passed"
        assert sampler.calls == 1
