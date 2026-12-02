"""Node events: the engine reports each node's start and end to a sink (#183).

The engine measures wall clock around a node's own execution
(``time.monotonic``) and reports it as the node ends, whatever way it ends.
Nothing is written into results: with no sink attached the engine reports
nothing, and with one the results are the same.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.core.execution.node_events import NodePath

SLEEP_S = 0.3
FAST_S = 0.15


class RecordingSink:
    """Collects events in arrival order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, NodePath, float | None, str | None]] = []

    def start(self, path: NodePath) -> None:
        self.events.append(("start", path, None, None))

    def end(self, path: NodePath, elapsed_s: float, status: str) -> None:
        self.events.append(("end", path, elapsed_s, status))

    def memo_hit(self, path: NodePath) -> None:
        return None

    def ends(self) -> dict[NodePath, tuple[float, str]]:
        return {
            p: (e, s)
            for kind, p, e, s in self.events
            if kind == "end" and e is not None and s is not None
        }

    def starts(self) -> list[NodePath]:
        return [p for kind, p, _, _ in self.events if kind == "start"]


def make_project(
    root: Path,
    agents: list[dict[str, Any]],
    children: dict[str, list[dict[str, Any]]] | None = None,
) -> Path:
    ens = root / "ensembles"
    ens.mkdir()
    for name, child_agents in (children or {}).items():
        (ens / f"{name}.yaml").write_text(
            yaml.dump({"name": name, "description": "c", "agents": child_agents})
        )
    path = ens / "root.yaml"
    path.write_text(yaml.dump({"name": "root", "description": "r", "agents": agents}))
    return path


async def run_with_sink(
    agents: list[dict[str, Any]],
    sink: Any,
    children: dict[str, list[dict[str, Any]]] | None = None,
    perf: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``agents`` as a root ensemble with ``sink`` attached (or not)."""
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        path = make_project(proj, agents, children)
        config = EnsembleLoader().load_from_file(str(path))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        if sink is not None:
            executor.attach_node_sink(sink)
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            result: dict[str, Any] = await executor.execute(config, "go")
    return result


@pytest.mark.asyncio
async def test_each_node_reports_start_then_its_own_wall_clock() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [
            {"name": "slow", "script": f"sleep {SLEEP_S}; echo ok"},
            {"name": "fast", "script": "echo ok"},
        ],
        sink,
    )
    ends = sink.ends()
    assert set(sink.starts()) == {("slow",), ("fast",)}
    assert ends[("slow",)][1] == "success"
    assert ends[("slow",)][0] >= SLEEP_S
    assert ends[("fast",)][0] < FAST_S
    # a node's start precedes its own end
    for name in ("slow", "fast"):
        kinds = [k for k, p, _, _ in sink.events if p == (name,)]
        assert kinds == ["start", "end"]


@pytest.mark.asyncio
async def test_a_child_ensemble_reports_under_its_parents_node() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [{"name": "seat", "ensemble": "child"}],
        sink,
        children={
            "child": [
                {"name": "slow", "script": f"sleep {SLEEP_S}; echo ok"},
                {"name": "fast", "script": "echo ok"},
            ]
        },
    )
    ends = sink.ends()
    assert ends[("seat", "slow")][0] >= SLEEP_S
    assert ends[("seat", "fast")][0] < FAST_S
    assert ends[("seat",)][0] >= ends[("seat", "slow")][0]
    # the parent started before its children did
    assert sink.starts().index(("seat",)) < sink.starts().index(("seat", "slow"))


NOT_OK = "echo '{\"ok\": false}'"


@pytest.mark.asyncio
async def test_a_loop_iteration_is_its_own_path_element() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [
            {
                "name": "round",
                "loop": {"body": "attempt", "until": "${ok}", "max_iterations": 2},
            }
        ],
        sink,
        children={
            "attempt": [
                {"name": "work", "script": f"sleep {SLEEP_S}; {NOT_OK}"},
                {"name": "quick", "script": "echo ok"},
            ]
        },
    )
    ends = sink.ends()
    for iteration in (1, 2):
        assert ends[("round", iteration, "work")][0] >= SLEEP_S
        assert ends[("round", iteration, "quick")][0] < FAST_S
    assert ends[("round",)][0] >= 2 * SLEEP_S


@pytest.mark.asyncio
async def test_a_loop_inside_a_loop_nests_both_iteration_elements() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [
            {
                "name": "outer",
                "loop": {"body": "mid", "until": "${ok}", "max_iterations": 2},
            }
        ],
        sink,
        children={
            "mid": [
                {
                    "name": "inner",
                    "loop": {"body": "leaf", "until": "${ok}", "max_iterations": 2},
                }
            ],
            "leaf": [{"name": "work", "script": NOT_OK}],
        },
    )
    paths = set(sink.ends())
    assert ("outer", 1, "inner", 1, "work") in paths
    assert ("outer", 2, "inner", 2, "work") in paths
