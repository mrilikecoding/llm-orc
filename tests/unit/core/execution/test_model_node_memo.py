"""A model node returns one result for every run of a scope (the memo)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_orc.core.execution.effects import EffectContext, effect_id
from llm_orc.core.execution.memo import MemoContext, prune
from tests.unit.core.execution.effect_helpers import (
    PICK,
    RENDERED,
    answer,
    effect_ensemble,
)
from tests.unit.core.execution.memo_helpers import (
    Sampler,
    response_of,
    run_memo,
    run_together,
    seat_ensemble,
)


def _memo(tmp_path: Path, scope: str = "turn-1") -> MemoContext:
    return MemoContext(scope=scope, directory=tmp_path / "memo")


class TestNoMemo:
    @pytest.mark.asyncio
    async def test_the_model_runs_on_every_run(self) -> None:
        sampler = Sampler()
        first = await run_memo(seat_ensemble(), sampler, None)
        second = await run_memo(seat_ensemble(), sampler, None)
        assert sampler.calls == 2
        assert response_of(first) == "sample-1"
        assert response_of(second) == "sample-2"


class TestOneScope:
    @pytest.mark.asyncio
    async def test_two_runs_share_the_first_sample(self, tmp_path: Path) -> None:
        sampler = Sampler()
        first = await run_memo(seat_ensemble(), sampler, _memo(tmp_path))
        second = await run_memo(seat_ensemble(), sampler, _memo(tmp_path))
        assert sampler.calls == 1
        assert response_of(first) == response_of(second) == "sample-1"

    @pytest.mark.asyncio
    async def test_another_scope_runs_again(self, tmp_path: Path) -> None:
        sampler = Sampler()
        await run_memo(seat_ensemble(), sampler, _memo(tmp_path, "turn-1"))
        other = await run_memo(seat_ensemble(), sampler, _memo(tmp_path, "turn-2"))
        assert sampler.calls == 2
        assert response_of(other) == "sample-2"


class TestContext:
    @pytest.mark.parametrize("scope", ["", None, 3])
    def test_the_scope_must_be_a_non_empty_string(
        self, tmp_path: Path, scope: object
    ) -> None:
        with pytest.raises(ValueError, match="scope"):
            MemoContext(scope=scope, directory=tmp_path)  # type: ignore[arg-type]


def _files(memo: MemoContext) -> list[Path]:
    return sorted(memo.directory.glob("*.json")) if memo.directory.exists() else []


class TestAMiss:
    @pytest.mark.asyncio
    async def test_a_changed_dependency_response_runs_again(
        self, tmp_path: Path
    ) -> None:
        sampler = Sampler()
        await run_memo(seat_ensemble(up="one"), sampler, _memo(tmp_path))
        await run_memo(seat_ensemble(up="two"), sampler, _memo(tmp_path))
        assert sampler.calls == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "change",
        [
            pytest.param({"prompt": "answer differently"}, id="prompt"),
            pytest.param({"profile": "q"}, id="profile"),
            pytest.param({"temperature": 0.9}, id="temperature"),
            pytest.param({"options": {"seed": 7}}, id="options"),
            pytest.param({"max_tokens": 50}, id="max_tokens"),
        ],
    )
    async def test_a_changed_config_runs_again(
        self, tmp_path: Path, change: dict[str, Any]
    ) -> None:
        sampler = Sampler()
        await run_memo(seat_ensemble(), sampler, _memo(tmp_path))
        await run_memo(seat_ensemble(**change), sampler, _memo(tmp_path))
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_a_change_that_only_routes_the_node_is_a_hit(
        self, tmp_path: Path
    ) -> None:
        sampler = Sampler()
        await run_memo(seat_ensemble(), sampler, _memo(tmp_path))
        await run_memo(seat_ensemble(timeout_seconds=99), sampler, _memo(tmp_path))
        assert sampler.calls == 1


def _write_ensembles(project: Path) -> None:
    ensembles = project / "ensembles"
    ensembles.mkdir()
    (ensembles / "kid.yaml").write_text(
        yaml.dump(
            {
                "name": "kid",
                "description": "a child with a model node named seat",
                "agents": [
                    {"name": "seat", "model_profile": "p", "system_prompt": "answer"}
                ],
            }
        )
    )
    (ensembles / "attempt.yaml").write_text(
        yaml.dump(
            {
                "name": "attempt",
                "description": "a loop body with a model node named seat",
                "agents": [
                    {"name": "seat", "model_profile": "p", "system_prompt": "answer"},
                    {
                        "name": "verdict",
                        "script": "echo '{\"ok\": false}'",
                        "depends_on": ["seat"],
                    },
                ],
            }
        )
    )


class TestNodePath:
    @pytest.mark.asyncio
    async def test_a_child_ensemble_node_is_not_the_parents_node_of_that_name(
        self, tmp_path: Path
    ) -> None:
        _write_ensembles(tmp_path)
        parent = {
            "name": "parent",
            "description": "seat, and a child that has a seat",
            "agents": [
                {"name": "seat", "model_profile": "p", "system_prompt": "answer"},
                {"name": "kid", "ensemble": "kid"},
            ],
        }
        sampler = Sampler()
        memo = _memo(tmp_path)
        await run_memo(parent, sampler, memo, project_dir=tmp_path)
        assert sampler.calls == 2
        await run_memo(parent, sampler, memo, project_dir=tmp_path)
        assert sampler.calls == 2
        assert len(_files(memo)) == 2

    @pytest.mark.asyncio
    async def test_a_node_of_two_loop_iterations_is_two_entries(
        self, tmp_path: Path
    ) -> None:
        _write_ensembles(tmp_path)
        parent = {
            "name": "parent",
            "description": "a loop over a body with a model node",
            "agents": [
                {
                    "name": "again",
                    "loop": {"body": "attempt", "until": "${ok}", "max_iterations": 2},
                }
            ],
        }
        sampler = Sampler()
        memo = _memo(tmp_path)
        await run_memo(parent, sampler, memo, project_dir=tmp_path)
        assert sampler.calls == 2
        await run_memo(parent, sampler, memo, project_dir=tmp_path)
        assert sampler.calls == 2
        assert len(_files(memo)) == 2


class TestOnlySuccessIsStored:
    @pytest.mark.asyncio
    async def test_a_failed_call_stores_nothing_and_the_next_run_calls_again(
        self, tmp_path: Path
    ) -> None:
        sampler = Sampler(fail=True)
        memo = _memo(tmp_path)
        failed = await run_memo(seat_ensemble(), sampler, memo)
        assert failed["results"]["seat"]["status"] == "failed"
        assert _files(memo) == []
        sampler.fail = False
        again = await run_memo(seat_ensemble(), sampler, memo)
        assert sampler.calls == 2
        assert response_of(again) == "sample-2"


class TestAnEntryThatIsGone:
    @pytest.mark.asyncio
    async def test_a_lost_entry_costs_one_run_and_the_new_sample_is_kept(
        self, tmp_path: Path
    ) -> None:
        sampler = Sampler()
        memo = _memo(tmp_path)
        await run_memo(seat_ensemble(), sampler, memo)
        for file in _files(memo):
            file.unlink()
        second = await run_memo(seat_ensemble(), sampler, memo)
        third = await run_memo(seat_ensemble(), sampler, memo)
        assert sampler.calls == 2
        assert response_of(second) == response_of(third) == "sample-2"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"response": 3}', ""])
    async def test_a_corrupt_entry_is_a_miss_and_is_replaced(
        self, tmp_path: Path, content: str
    ) -> None:
        sampler = Sampler()
        memo = _memo(tmp_path)
        await run_memo(seat_ensemble(), sampler, memo)
        for file in _files(memo):
            file.write_text(content)
        second = await run_memo(seat_ensemble(), sampler, memo)
        third = await run_memo(seat_ensemble(), sampler, memo)
        assert sampler.calls == 2
        assert response_of(second) == response_of(third) == "sample-2"


class TestTwoRunsAtOnce:
    @pytest.mark.asyncio
    async def test_both_return_the_one_stored_result(self, tmp_path: Path) -> None:
        sampler = Sampler(delay=0.05)
        memo = _memo(tmp_path)
        first, second = await run_together(seat_ensemble(), sampler, memo, 2)
        assert response_of(first) == response_of(second)
        assert len(_files(memo)) == 1
        later = await run_memo(seat_ensemble(), sampler, memo)
        assert response_of(later) == response_of(first)


class TestOnlyModelNodesAreStored:
    @pytest.mark.asyncio
    async def test_script_and_client_nodes_leave_no_entry(self, tmp_path: Path) -> None:
        memo = _memo(tmp_path)
        effects = EffectContext(ledger={}, turn_salt="turn-1", nonce="0123456789ab")
        await run_memo(effect_ensemble(), Sampler(), memo, effects=effects)
        assert _files(memo) == []

    @pytest.mark.asyncio
    async def test_a_run_stores_one_entry_per_model_node_and_none_whole(
        self, tmp_path: Path
    ) -> None:
        _write_ensembles(tmp_path)
        parent = {
            "name": "parent",
            "description": "a child that has a model node",
            "agents": [
                {"name": "up", "script": "echo one"},
                {"name": "kid", "ensemble": "kid", "depends_on": ["up"]},
            ],
        }
        memo = _memo(tmp_path)
        await run_memo(parent, Sampler(), memo, project_dir=tmp_path)
        assert len(_files(memo)) == 1


class TestReplayAcrossASuspension:
    @staticmethod
    def _ensemble() -> dict[str, Any]:
        return {
            "name": "replay",
            "description": "a model node upstream of a client effect",
            "agents": [
                {"name": "seat", "model_profile": "p", "system_prompt": "answer"},
                {
                    "name": "pick",
                    "script": f"echo '{PICK}'",
                    "depends_on": ["seat"],
                },
                {
                    "name": "run",
                    "client": "run",
                    "command": "${pick.command}",
                    "args": "${pick.args}",
                    "depends_on": ["pick"],
                },
                {"name": "after", "script": "echo after", "depends_on": ["run"]},
            ],
        }

    @pytest.mark.asyncio
    async def test_the_run_that_suspends_stores_the_model_node_for_the_next(
        self, tmp_path: Path
    ) -> None:
        sampler = Sampler()
        memo = _memo(tmp_path)
        first = await run_memo(
            self._ensemble(),
            sampler,
            memo,
            effects=EffectContext(ledger={}, turn_salt="turn-1", nonce="0123456789ab"),
        )
        assert first["results"]["run"]["status"] == "suspended"
        call = effect_id("turn-1", "0123456789ab", ("run",), {"command": RENDERED})
        answered = EffectContext(
            ledger={call: answer(call, "3 passed")},
            turn_salt="turn-1",
            nonce="0123456789ab",
        )
        second = await run_memo(self._ensemble(), sampler, memo, effects=answered)
        assert second["results"]["run"]["status"] == "success"
        assert sampler.calls == 1
        assert response_of(second) == response_of(first) == "sample-1"


class TestAHit:
    @pytest.mark.asyncio
    async def test_a_hit_is_reported_as_one_and_spends_no_tokens(
        self, tmp_path: Path
    ) -> None:
        memo = _memo(tmp_path)
        first_events: list[tuple[str, dict[str, Any]]] = []
        second_events: list[tuple[str, dict[str, Any]]] = []
        first = await run_memo(seat_ensemble(), Sampler(), memo, events=first_events)
        second = await run_memo(seat_ensemble(), Sampler(), memo, events=second_events)

        def seat_done(events: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
            return next(
                d
                for kind, d in events
                if kind == "agent_completed" and d["agent_name"] == "seat"
            )

        assert "memo_hit" not in seat_done(first_events)
        assert seat_done(second_events)["memo_hit"] is True
        assert any(
            k == "agent_started" and d["agent_name"] == "seat" for k, d in second_events
        )
        assert second["results"]["seat"]["model_substituted"] is False
        assert first["metadata"]["usage"]["totals"]["total_tokens"] == 10
        assert second["metadata"]["usage"]["totals"]["total_tokens"] == 0


class TestPrune:
    def test_old_entries_go_and_fresh_ones_stay(self, tmp_path: Path) -> None:
        old, fresh = tmp_path / "a.json", tmp_path / "b.json"
        stray = tmp_path / "c.9.tmp"
        other = tmp_path / "notes.txt"
        for file in (old, fresh, stray, other):
            file.write_text("{}")
        long_ago = time.time() - 3 * 24 * 3600
        for file in (old, stray, other):
            os.utime(file, (long_ago, long_ago))
        assert prune(tmp_path) == 2
        assert not old.exists()
        assert not stray.exists()
        assert fresh.exists()
        assert other.exists()

    def test_the_age_is_a_parameter(self, tmp_path: Path) -> None:
        file = tmp_path / "a.json"
        file.write_text("{}")
        hour_ago = time.time() - 3600
        os.utime(file, (hour_ago, hour_ago))
        assert prune(tmp_path, max_age_s=7200) == 0
        assert prune(tmp_path, max_age_s=1800) == 1

    def test_a_missing_directory_is_nothing_to_remove(self, tmp_path: Path) -> None:
        assert prune(tmp_path / "absent") == 0
