"""Suspended fan-out instances: the aggregate waits, nothing runs on partial input."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_orc.core.execution.effects import EffectContext, EffectRecord
from tests.unit.core.execution.effect_helpers import PICK, Run, answer, run_ensemble

SALT = "turn-1"
NONCE = "0123456789ab"


def _write_child(project: Path, agents: list[dict[str, Any]]) -> None:
    ensembles = project / "ensembles"
    ensembles.mkdir(exist_ok=True)
    (ensembles / "seat.yaml").write_text(
        yaml.dump({"name": "seat", "description": "a seat", "agents": agents})
    )


def _child_agents(second: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    agents: list[dict[str, Any]] = [
        {"name": "c-pick", "script": f"echo '{PICK}'"},
        {
            "name": "c-run",
            "client": "run",
            "command": "${c-pick.command}",
            "args": "${c-pick.args}",
            "depends_on": ["c-pick"],
        },
    ]
    if second is not None:
        agents.append(second)
    return agents


def _parent(kind: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "parent",
        "description": "a fan-out over a seat",
        "agents": [
            {"name": "src", "script": "echo '[1,2,3]'"},
            {"name": "scan", "depends_on": ["src"], "fan_out": True, **kind},
            {"name": "join", "script": "echo joined", "depends_on": ["scan"]},
            {
                "name": "h",
                "script": "echo handled",
                "depends_on": ["scan"],
                "on_dependency_failure": "run",
            },
        ],
    }


def _ensemble_parent() -> dict[str, Any]:
    return _parent({"ensemble": "seat"})


def _context() -> EffectContext:
    return EffectContext(ledger={}, turn_salt=SALT, nonce=NONCE)


class TestSuspendedInstances:
    @pytest.mark.asyncio
    async def test_the_aggregate_is_suspended_and_nothing_downstream_runs(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path, _child_agents())
        run: Run = await run_ensemble(
            _ensemble_parent(), _context(), project_dir=tmp_path
        )
        assert run.status("scan") == "suspended"
        assert run.results["scan"]["outcome"] == "suspended"
        assert run.status("join") == "suspended"
        assert run.status("h") == "suspended"
        assert run.result["status"] == "suspended"
        assert run.context is not None
        assert len({c.id for c in run.context.pending}) == 3

    @pytest.mark.asyncio
    async def test_the_same_shape_through_dispatch_holds(self, tmp_path: Path) -> None:
        _write_child(tmp_path, _child_agents())
        ensemble = _parent({"dispatch": "${tgt.target}"})
        ensemble["agents"].insert(
            1, {"name": "tgt", "script": 'echo \'{"target":"seat"}\''}
        )
        run = await run_ensemble(ensemble, _context(), project_dir=tmp_path)
        assert run.status("scan") == "suspended"
        assert run.status("join") == "suspended"
        assert run.status("h") == "suspended"
        assert run.context is not None
        assert len({c.id for c in run.context.pending}) == 3

    @pytest.mark.asyncio
    async def test_a_failed_and_a_suspended_instance_stay_suspended_with_errors(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path, _child_agents())
        first = await run_ensemble(_ensemble_parent(), _context(), project_dir=tmp_path)
        assert first.context is not None
        ids = [c.id for c in first.context.pending]
        forged = EffectRecord(ids[0], "write", {"command": "x"}, "forged")
        context = EffectContext(ledger={ids[0]: forged}, turn_salt=SALT, nonce=NONCE)
        run = await run_ensemble(_ensemble_parent(), context, project_dir=tmp_path)
        statuses = [i["status"] for i in run.results["scan"]["instances"]]
        assert sorted(statuses) == ["failed", "suspended", "suspended"]
        assert run.status("scan") == "suspended"
        assert run.results["scan"]["has_errors"] is True
        assert run.status("join") == "suspended"
        assert run.status("h") == "suspended"
        assert run.result["has_errors"] is True
        assert run.context is not None
        assert len(run.context.pending) == 2


class TestSuspendedInstanceWithFailure:
    @pytest.mark.asyncio
    async def test_a_childs_failure_in_a_suspended_instance_shows_on_the_run(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path, _child_agents({"name": "bad", "script": "exit 1"}))
        run = await run_ensemble(_ensemble_parent(), _context(), project_dir=tmp_path)
        assert run.status("scan") == "suspended"
        assert run.results["scan"]["has_errors"] is True
        assert run.result["has_errors"] is True


class TestAnswers:
    @pytest.mark.asyncio
    async def test_a_partly_answered_fan_out_is_still_suspended(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path, _child_agents())
        first = await run_ensemble(_ensemble_parent(), _context(), project_dir=tmp_path)
        assert first.context is not None
        ids = [c.id for c in first.context.pending]
        context = EffectContext(
            ledger={ids[0]: answer(ids[0], "1 passed")}, turn_salt=SALT, nonce=NONCE
        )
        run = await run_ensemble(_ensemble_parent(), context, project_dir=tmp_path)
        statuses = [i["status"] for i in run.results["scan"]["instances"]]
        assert sorted(statuses) == ["success", "suspended", "suspended"]
        assert run.status("scan") == "suspended"
        assert run.status("join") == "suspended"
        assert run.status("h") == "suspended"
        assert run.context is not None
        assert len(run.context.pending) == 2

    @pytest.mark.asyncio
    async def test_a_fully_answered_fan_out_equals_a_straight_through_run(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path, _child_agents())
        first = await run_ensemble(_ensemble_parent(), _context(), project_dir=tmp_path)
        assert first.context is not None
        ledger = {c.id: answer(c.id, "1 passed") for c in first.context.pending}
        context = EffectContext(ledger=ledger, turn_salt=SALT, nonce=NONCE)
        resumed = await run_ensemble(_ensemble_parent(), context, project_dir=tmp_path)

        straight_dir = tmp_path / "straight"
        straight_dir.mkdir()
        stands_in: list[dict[str, Any]] = _child_agents()
        stands_in[1] = {"name": "c-run", "script": "echo x", "depends_on": ["c-pick"]}
        _write_child(straight_dir, stands_in)
        straight = await run_ensemble(
            _ensemble_parent(), _context(), project_dir=straight_dir
        )

        assert resumed.result["status"] == straight.result["status"] == "completed"
        assert resumed.context is not None
        assert resumed.context.pending == []
        for name in ("src", "scan", "join", "h"):
            assert resumed.status(name) == straight.status(name) == "success"
        assert (
            resumed.results["scan"]["instances"]
            == (straight.results["scan"]["instances"])
        )
        for name in ("join", "h"):
            assert (
                resumed.results[name]["response"]
                == (straight.results[name]["response"])
            )


class TestOrdinaryFanOut:
    @pytest.mark.asyncio
    async def test_a_fan_out_with_no_suspended_instance_is_gathered_as_before(
        self,
    ) -> None:
        ensemble = {
            "name": "plain",
            "description": "an ordinary fan-out",
            "agents": [
                {"name": "src", "script": "echo '[1,2]'"},
                {
                    "name": "each",
                    "script": "echo item",
                    "depends_on": ["src"],
                    "fan_out": True,
                },
            ],
        }
        run = await run_ensemble(ensemble, None)
        each = run.results["each"]
        assert each["status"] == "success"
        assert each["outcome"] == "succeeded"
        assert each["has_errors"] is False
        assert each["fan_out"] is True
        assert len(each["response"]) == 2
        assert each["instances"] == [
            {"index": 0, "status": "success"},
            {"index": 1, "status": "success"},
        ]
