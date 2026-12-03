"""Suspension crosses ``dispatch:``, ``ensemble:`` and stops at ``loop:``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_orc.core.execution.effects import EffectContext, EffectRecord, effect_id
from tests.unit.core.execution.effect_helpers import (
    PICK,
    RENDERED,
    Run,
    answer,
    run_ensemble,
)

SALT = "turn-1"
NONCE = "0123456789ab"
CHILD_AGENTS: list[dict[str, Any]] = [
    {"name": "c-pick", "script": f"echo '{PICK}'"},
    {
        "name": "c-run",
        "client": "run",
        "command": "${c-pick.command}",
        "args": "${c-pick.args}",
        "depends_on": ["c-pick"],
    },
    {"name": "c-after", "script": "echo child-after", "depends_on": ["c-run"]},
]
STRAIGHT_CHILD_AGENTS: list[dict[str, Any]] = [
    CHILD_AGENTS[0],
    {"name": "c-run", "script": "echo stands-in", "depends_on": ["c-pick"]},
    CHILD_AGENTS[2],
]


def _write_child(project: Path, agents: list[dict[str, Any]] = CHILD_AGENTS) -> None:
    ensembles = project / "ensembles"
    ensembles.mkdir(exist_ok=True)
    (ensembles / "seat.yaml").write_text(
        yaml.dump({"name": "seat", "description": "a seat", "agents": agents})
    )


def _parent(kind: dict[str, Any], name: str = "seat") -> dict[str, Any]:
    return {
        "name": "parent",
        "description": "a parent with one child node",
        "agents": [
            {"name": "pick", "script": 'echo \'{"target":"seat"}\''},
            {"name": "alone", "script": "echo alone"},
            {"name": name, "depends_on": ["pick"], **kind},
            {"name": "after", "script": "echo after", "depends_on": [name]},
            {
                "name": "handler",
                "script": "echo handled",
                "depends_on": [name],
                "on_dependency_failure": "run",
            },
        ],
    }


def _dispatch_parent() -> dict[str, Any]:
    return _parent({"dispatch": "${pick.target}"})


def _ensemble_parent() -> dict[str, Any]:
    return _parent({"ensemble": "seat"})


def _call_id(parent_node: str = "seat") -> str:
    return effect_id(SALT, NONCE, (parent_node, "c-run"), {"command": RENDERED})


def _context(*records: EffectRecord) -> EffectContext:
    return EffectContext(ledger={r.id: r for r in records}, turn_salt=SALT, nonce=NONCE)


def _statuses(run: Run) -> dict[str, str]:
    return {name: str(record["status"]) for name, record in run.results.items()}


PARENTS = [
    pytest.param(_dispatch_parent, id="dispatch"),
    pytest.param(_ensemble_parent, id="ensemble"),
]


class TestSuspendedChild:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_the_parent_node_is_suspended_not_failed_or_success(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        assert run.status("seat") == "suspended"
        assert run.results["seat"]["outcome"] == "suspended"
        assert run.result["has_errors"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_dependents_including_on_dependency_failure_run_suspend(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        assert run.status("after") == "suspended"
        assert run.status("handler") == "suspended"
        assert run.status("alone") == "success"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_the_child_pending_call_is_in_the_parent_context(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        assert run.context is not None
        assert [(c.id, c.args) for c in run.context.pending] == [
            (_call_id(), {"command": RENDERED})
        ]

    @pytest.mark.asyncio
    async def test_node_times_report_the_parent_node_suspended(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(_dispatch_parent(), _context(), project_dir=tmp_path)
        assert run.sink.ends[("seat",)] == "suspended"
        assert run.sink.ends[("seat", "c-run")] == "suspended"


class TestSuspendedChildWithFailure:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_the_childs_failure_shows_on_the_suspended_parent(
        self, parent: Any, tmp_path: Path
    ) -> None:
        agents = [*CHILD_AGENTS[:2], {"name": "bad", "script": "exit 1"}]
        _write_child(tmp_path, agents)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        assert run.status("seat") == "suspended"
        assert run.results["seat"]["has_errors"] is True
        assert run.result["status"] == "suspended"
        assert run.result["has_errors"] is True
        child = json.loads(run.results["seat"]["response"])
        assert child["results"]["bad"]["status"] == "failed"
        assert child["results"]["c-run"]["status"] == "suspended"
        assert run.context is not None
        assert [c.id for c in run.context.pending] == [_call_id()]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_a_clean_suspended_child_still_reports_no_errors(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        assert run.results["seat"]["has_errors"] is False
        assert run.result["has_errors"] is False


class TestSuspendedChildRecords:
    """A suspended child's node results stay on the parent node, in the shape
    a completed child's do: the child's result as JSON in ``response``."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_the_parent_keeps_the_nodes_that_ran_and_the_suspended_one(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        node = run.results["seat"]
        assert node["status"] == "suspended"
        child = json.loads(node["response"])
        assert child["status"] == "suspended"
        assert child["results"]["c-pick"]["status"] == "success"
        assert json.loads(child["results"]["c-pick"]["response"])["command"] == (
            "pytest"
        )
        assert child["results"]["c-run"]["status"] == "suspended"
        assert child["results"]["c-run"]["response"] is None
        assert child["results"]["c-after"]["status"] == "suspended"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_keeping_the_child_changes_nothing_else(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        run = await run_ensemble(parent(), _context(), project_dir=tmp_path)
        node = run.results["seat"]
        assert node["outcome"] == "suspended"
        assert node["has_errors"] is False
        assert run.result["status"] == "suspended"
        assert run.result["has_errors"] is False
        assert run.context is not None
        assert [c.id for c in run.context.pending] == [_call_id()]
        assert run.result["pending"] == [
            {"id": _call_id(), "kind": "run", "command": RENDERED}
        ]

    @pytest.mark.asyncio
    async def test_a_suspended_grandchild_is_kept_inside_the_child(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        (tmp_path / "ensembles" / "wrapper.yaml").write_text(
            yaml.dump(
                {
                    "name": "wrapper",
                    "description": "holds the seat",
                    "agents": [
                        {"name": "w-first", "script": "echo first"},
                        {"name": "inner", "ensemble": "seat"},
                    ],
                }
            )
        )
        ensemble = _parent({"ensemble": "wrapper"}, name="outer")
        run = await run_ensemble(ensemble, _context(), project_dir=tmp_path)
        assert run.status("outer") == "suspended"
        child = json.loads(run.results["outer"]["response"])
        assert child["results"]["w-first"]["status"] == "success"
        assert child["results"]["inner"]["status"] == "suspended"
        grandchild = json.loads(child["results"]["inner"]["response"])
        assert grandchild["results"]["c-pick"]["status"] == "success"
        assert grandchild["results"]["c-run"]["status"] == "suspended"

    @pytest.mark.asyncio
    async def test_a_suspended_fan_out_instance_keeps_its_child(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        ensemble = _parent({"ensemble": "seat", "fan_out": True})
        ensemble["agents"][0] = {"name": "pick", "script": "echo '[\"a\"]'"}
        run = await run_ensemble(ensemble, _context(), project_dir=tmp_path)
        assert run.status("seat") == "suspended"
        instances = run.results["seat"]["response"]
        assert len(instances) == 1
        child = json.loads(instances[0])
        assert child["results"]["c-pick"]["status"] == "success"
        assert child["results"]["c-run"]["status"] == "suspended"


class TestCompletedChildRecord:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_a_completed_child_is_kept_as_its_result_json(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        context = _context(answer(_call_id(), "1 passed"))
        run = await run_ensemble(parent(), context, project_dir=tmp_path)
        node = run.results["seat"]
        child = json.loads(node["response"])
        assert sorted(child) == [
            "deliverable",
            "ensemble",
            "execution_order",
            "has_errors",
            "input",
            "metadata",
            "results",
            "status",
        ]
        assert sorted(node) == [
            "has_errors",
            "model_substituted",
            "outcome",
            "response",
            "status",
        ]
        assert sorted(child["results"]["c-pick"]) == [
            "agent_requests",
            "has_errors",
            "model_substituted",
            "outcome",
            "response",
            "status",
        ]
        assert child["status"] == "completed"
        assert list(child["results"]) == ["c-pick", "c-run", "c-after"]


class TestAnsweredChild:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_the_second_run_completes_with_nothing_pending(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        context = _context(answer(_call_id(), "1 passed"))
        run = await run_ensemble(parent(), context, project_dir=tmp_path)
        assert run.status("seat") == "success"
        assert run.status("after") == "success"
        assert run.status("handler") == "success"
        assert run.context is not None
        assert run.context.pending == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent", PARENTS)
    async def test_it_equals_a_straight_through_run(
        self, parent: Any, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        context = _context(answer(_call_id(), "1 passed"))
        resumed = await run_ensemble(parent(), context, project_dir=tmp_path)

        straight_dir = tmp_path / "straight"
        straight_dir.mkdir()
        _write_child(straight_dir, STRAIGHT_CHILD_AGENTS)
        straight = await run_ensemble(parent(), _context(), project_dir=straight_dir)

        assert _statuses(resumed) == _statuses(straight)
        for name in ("pick", "alone", "after", "handler"):
            assert (
                resumed.results[name]["response"] == straight.results[name]["response"]
            )
        child = json.loads(resumed.results["seat"]["response"])["results"]
        straight_child = json.loads(straight.results["seat"]["response"])["results"]
        assert child["c-after"]["response"] == straight_child["c-after"]["response"]
        assert json.loads(child["c-run"]["response"])["output"] == "1 passed"

    @pytest.mark.asyncio
    async def test_the_same_effect_under_two_parents_has_two_ids(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        ensemble = _dispatch_parent()
        ensemble["agents"].append(
            {"name": "seat2", "dispatch": "${pick.target}", "depends_on": ["pick"]}
        )
        run = await run_ensemble(ensemble, _context(), project_dir=tmp_path)
        assert run.context is not None
        ids = sorted(c.id for c in run.context.pending)
        assert ids == sorted([_call_id("seat"), _call_id("seat2")])
        assert len(set(ids)) == 2


class TestLoopBody:
    @pytest.mark.asyncio
    async def test_an_effect_in_a_loop_body_fails_loudly(self, tmp_path: Path) -> None:
        _write_child(tmp_path)
        ensemble = _parent(
            {"loop": {"body": "seat", "until": "${done}", "max_iterations": 2}},
            name="again",
        )
        run = await run_ensemble(ensemble, _context(), project_dir=tmp_path)
        assert run.status("again") == "failed"
        assert "not supported yet" in run.results["again"]["error"]
        assert run.context is not None
        assert run.context.pending == []

    @pytest.mark.asyncio
    async def test_an_effect_nested_below_a_loop_body_fails_and_asks_nothing(
        self, tmp_path: Path
    ) -> None:
        _write_child(tmp_path)
        (tmp_path / "ensembles" / "wrapper.yaml").write_text(
            yaml.dump(
                {
                    "name": "wrapper",
                    "description": "holds the seat",
                    "agents": [{"name": "inner", "ensemble": "seat"}],
                }
            )
        )
        ensemble = _parent(
            {"loop": {"body": "wrapper", "until": "${done}", "max_iterations": 2}},
            name="again",
        )
        run = await run_ensemble(ensemble, _context(), project_dir=tmp_path)
        assert run.status("again") == "failed"
        assert run.context is not None
        assert run.context.pending == []
