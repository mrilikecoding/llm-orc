"""Integration: the guard predicate skips a node in the real executor."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory


async def _run(ensemble_yaml: dict[str, Any]) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(ensemble_yaml, f)
        yaml_path = f.name
    try:
        config = EnsembleLoader().load_from_file(yaml_path)
        executor = ExecutorFactory.create_root_executor()
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            result: dict[str, Any] = await executor.execute(config, "go")
        return result
    finally:
        Path(yaml_path).unlink()


@pytest.mark.asyncio
async def test_guarded_node_skipped_when_predicate_false() -> None:
    """A node whose `when` is false does not execute; it is recorded skipped."""
    result = await _run(
        {
            "name": "guard-skip-test",
            "description": "guard skips a node",
            "agents": [
                {"name": "gate", "script": "echo '{\"ok\": false}'"},
                {
                    "name": "build",
                    "script": "echo built",
                    "depends_on": ["gate"],
                    "when": "${gate.ok}",
                },
            ],
        }
    )
    assert result["results"]["gate"]["status"] == "success"
    assert result["results"]["build"]["status"] == "skipped"


@pytest.mark.asyncio
async def test_guarded_node_runs_when_predicate_true() -> None:
    """A node whose `when` is true executes normally."""
    result = await _run(
        {
            "name": "guard-run-test",
            "description": "guard lets a node run",
            "agents": [
                {"name": "gate", "script": "echo '{\"ok\": true}'"},
                {
                    "name": "build",
                    "script": "echo built",
                    "depends_on": ["gate"],
                    "when": "${gate.ok}",
                },
            ],
        }
    )
    assert result["results"]["build"]["status"] == "success"


@pytest.mark.asyncio
async def test_route_and_judge_branches_then_joins() -> None:
    """Router picks a branch; the untaken branch skips; the join runs on
    whichever branch fired. This is the route-and-judge pattern end to end."""
    result = await _run(
        {
            "name": "route-and-judge",
            "description": "branch on a router choice, then join",
            "agents": [
                {"name": "router", "script": 'echo \'{"choice": "code"}\''},
                {
                    "name": "code-branch",
                    "script": "echo coded",
                    "depends_on": ["router"],
                    "when": '${router.choice} == "code"',
                },
                {
                    "name": "prose-branch",
                    "script": "echo prosed",
                    "depends_on": ["router"],
                    "when": '${router.choice} == "prose"',
                },
                {
                    "name": "join",
                    "script": "echo joined",
                    "depends_on": ["code-branch", "prose-branch"],
                },
            ],
        }
    )
    assert result["results"]["code-branch"]["status"] == "success"
    assert result["results"]["prose-branch"]["status"] == "skipped"
    # the join runs because at least one branch fired
    assert result["results"]["join"]["status"] == "success"


def _json_script(payload: str) -> str:
    return f"echo '{payload}'"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("a", "b", "runs"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
async def test_and_runs_the_node_only_when_both_clauses_hold(
    a: bool, b: bool, runs: bool
) -> None:
    result = await _run(
        {
            "name": "guard-and",
            "description": "and in a when",
            "agents": [
                {"name": "a", "script": _json_script(f'{{"ok": {str(a).lower()}}}')},
                {"name": "b", "script": _json_script(f'{{"ok": {str(b).lower()}}}')},
                {
                    "name": "both",
                    "script": "echo built",
                    "depends_on": ["a", "b"],
                    "when": "${a.ok} and ${b.ok}",
                },
            ],
        }
    )
    assert result["results"]["both"]["status"] == ("success" if runs else "skipped")


@pytest.mark.asyncio
async def test_and_inside_a_quoted_literal_is_one_comparison() -> None:
    result = await _run(
        {
            "name": "guard-quoted-and",
            "description": "a quoted literal containing and",
            "agents": [
                {
                    "name": "a",
                    "script": _json_script('{"name": "salt and pepper", "ok": true}'),
                },
                {
                    "name": "hit",
                    "script": "echo hit",
                    "depends_on": ["a"],
                    "when": '${a.name} == "salt and pepper" and ${a.ok}',
                },
                {
                    "name": "miss",
                    "script": "echo miss",
                    "depends_on": ["a"],
                    "when": '${a.name} == "salt" and ${a.ok}',
                },
            ],
        }
    )
    assert result["results"]["hit"]["status"] == "success"
    assert result["results"]["miss"]["status"] == "skipped"


async def _run_with_input(
    agents: list[dict[str, Any]], input_data: str
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"name": "guard-input", "description": "d", "agents": agents}, f)
        yaml_path = f.name
    try:
        config = EnsembleLoader().load_from_file(yaml_path)
        executor = ExecutorFactory.create_root_executor()
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            result: dict[str, Any] = await executor.execute(config, input_data)
        return result
    finally:
        Path(yaml_path).unlink()


def _input_guarded(when: str) -> list[dict[str, Any]]:
    return [{"name": "n", "script": "echo ran", "when": when}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_data", "runs"),
    [
        ('{"flag": true}', True),
        ('{"flag": false}', False),
        ('{"other": 1}', False),
        ("not json at all", False),
        ('["flag"]', False),
    ],
)
async def test_when_reads_a_field_of_the_ensemble_input(
    input_data: str, runs: bool
) -> None:
    result = await _run_with_input(_input_guarded("${input.flag}"), input_data)
    assert result["results"]["n"]["status"] == ("success" if runs else "skipped")


@pytest.mark.asyncio
async def test_input_field_compares_with_a_literal_and_joins_with_and() -> None:
    agents = _input_guarded('${input.mode} == "deep" and ${input.on}')
    deep = await _run_with_input(agents, '{"mode": "deep", "on": true}')
    quick = await _run_with_input(agents, '{"mode": "quick", "on": true}')
    assert deep["results"]["n"]["status"] == "success"
    assert quick["results"]["n"]["status"] == "skipped"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_data", "runs"),
    [
        ('{"opts": {"deep": true}}', True),
        ('{"opts": {"deep": false}}', False),
        ('{"opts": {}}', False),
        ('{"opts": "deep"}', False),
    ],
)
async def test_when_reads_a_nested_field_of_the_ensemble_input(
    input_data: str, runs: bool
) -> None:
    result = await _run_with_input(_input_guarded("${input.opts.deep}"), input_data)
    assert result["results"]["n"]["status"] == ("success" if runs else "skipped")


@pytest.mark.asyncio
async def test_a_node_named_input_wins_over_the_ensemble_input() -> None:
    agents: list[dict[str, Any]] = [
        {"name": "input", "script": _json_script('{"flag": false}')},
        {
            "name": "n",
            "script": "echo ran",
            "depends_on": ["input"],
            "when": "${input.flag}",
        },
    ]
    result = await _run_with_input(agents, '{"flag": true}')
    assert result["results"]["n"]["status"] == "skipped"


def _fan_out_guard(ok: str) -> dict[str, Any]:
    return {
        "name": "guard-fan-out-instance",
        "description": "when: reads one instance of a fan-out node",
        "agents": [
            {"name": "lister", "script": "echo '[1, 2]'"},
            {
                "name": "scan",
                "script": f"echo '{{\"ok\": {ok}}}'",
                "depends_on": ["lister"],
                "fan_out": True,
            },
            {
                "name": "report",
                "script": "echo reported",
                "depends_on": ["scan"],
                "when": "${scan[0].ok}",
            },
        ],
    }


@pytest.mark.asyncio
async def test_when_reads_a_fan_out_instance_and_runs_on_true() -> None:
    result = await _run(_fan_out_guard("true"))
    assert result["results"]["report"]["status"] == "success"


@pytest.mark.asyncio
async def test_when_reads_a_fan_out_instance_and_skips_on_false() -> None:
    result = await _run(_fan_out_guard("false"))
    assert result["results"]["report"]["status"] == "skipped"


@pytest.mark.asyncio
async def test_parent_node_error_names_the_child_that_does_not_load() -> None:
    """A child with a malformed predicate fails its parent's node, and the
    error names the child ensemble, not only the agent and the predicate."""
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        ens = proj / "ensembles"
        ens.mkdir()
        (ens / "broken-child.yaml").write_text(
            yaml.dump(
                {
                    "name": "broken-child",
                    "description": "child",
                    "agents": [
                        {"name": "a", "script": "echo '{}'"},
                        {
                            "name": "n",
                            "script": "echo n",
                            "depends_on": ["a"],
                            "when": "${a.ok} or ${a.no}",
                        },
                    ],
                }
            )
        )
        parent_path = ens / "parent.yaml"
        parent_path.write_text(
            yaml.dump(
                {
                    "name": "parent",
                    "description": "parent",
                    "agents": [{"name": "call", "ensemble": "broken-child"}],
                }
            )
        )
        config = EnsembleLoader().load_from_file(str(parent_path))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            result: dict[str, Any] = await executor.execute(config, "go")

    node = result["results"]["call"]
    assert node["status"] == "failed"
    assert "Ensemble 'broken-child'" in node["error"]
    assert "invalid predicate" in node["error"]


def _gate(name: str, ok: bool, *deps: str) -> dict[str, Any]:
    node: dict[str, Any] = {
        "name": name,
        "script": f"echo '{{\"ok\": {str(ok).lower()}}}'",
    }
    if deps:
        node["depends_on"] = list(deps)
    return node


def _guard_reading_earlier_phase(ok: bool) -> dict[str, Any]:
    """`n` runs in phase 3 and reads `z`, a phase-0 node it does not depend on."""
    return {
        "name": "earlier-phase-guard",
        "description": "a guard may read any node of an earlier phase",
        "agents": [
            _gate("g", True),
            _gate("x", True, "g"),
            _gate("y", True, "x"),
            _gate("z", ok),
            {
                "name": "n",
                "script": "echo n",
                "depends_on": ["y"],
                "when": "${z.ok}",
            },
        ],
    }


@pytest.mark.asyncio
async def test_guard_reads_a_node_of_an_earlier_phase_it_does_not_depend_on() -> None:
    ran = await _run(_guard_reading_earlier_phase(True))
    skipped = await _run(_guard_reading_earlier_phase(False))
    assert ran["results"]["n"]["status"] == "success"
    assert skipped["results"]["n"]["status"] == "skipped"


@pytest.mark.asyncio
async def test_guard_reads_a_sibling_of_its_dependency() -> None:
    """`a` and `b` share phase 0, so `b` has run when `n` is guarded."""

    def ensemble(ok: bool) -> dict[str, Any]:
        return {
            "name": "sibling-guard",
            "description": "a guard may read a sibling of its dependency",
            "agents": [
                _gate("a", True),
                _gate("b", ok),
                {
                    "name": "n",
                    "script": "echo n",
                    "depends_on": ["a"],
                    "when": "${b.ok}",
                },
            ],
        }

    assert (await _run(ensemble(True)))["results"]["n"]["status"] == "success"
    assert (await _run(ensemble(False)))["results"]["n"]["status"] == "skipped"


@pytest.mark.asyncio
async def test_guard_on_a_node_of_the_same_phase_is_refused_at_load() -> None:
    ensemble = {
        "name": "same-phase-guard",
        "description": "the guard would read a node that has not run",
        "agents": [
            _gate("a", True),
            {"name": "n", "script": "echo n", "when": "${a.ok}"},
        ],
    }
    with pytest.raises(ValueError, match=r"not have run yet.*depends_on"):
        await _run(ensemble)
