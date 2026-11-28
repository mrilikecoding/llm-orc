"""Node events survive every way a node can end (#183).

A failed child, a failed loop, a timeout, a raise inside the engine and a
cancellation all still report their ``end``, and a failing parent keeps the
rows its children already wrote.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from tests.unit.core.execution.test_node_events import (
    SLEEP_S,
    RecordingSink,
    make_project,
    run_with_sink,
)


@pytest.mark.asyncio
async def test_a_failed_child_ensemble_keeps_its_inner_rows() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [{"name": "seat", "ensemble": "child"}],
        sink,
        children={"child": [{"name": "bad", "script": f"sleep {SLEEP_S}; exit 3"}]},
    )
    ends = sink.ends()
    assert ends[("seat", "bad")][1] == "failed"
    assert ends[("seat", "bad")][0] >= SLEEP_S
    assert ends[("seat",)][1] == "failed"


@pytest.mark.asyncio
async def test_a_failed_loop_keeps_its_iteration_rows() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [
            {
                "name": "round",
                "loop": {"body": "attempt", "until": "${ok}", "max_iterations": 2},
            }
        ],
        sink,
        children={"attempt": [{"name": "bad", "script": "exit 3"}]},
    )
    ends = sink.ends()
    assert ends[("round", 1, "bad")][1] == "failed"
    assert ends[("round",)][1] == "failed"


@pytest.mark.asyncio
async def test_a_timed_out_node_reports_about_its_limit_and_its_children() -> None:
    sink = RecordingSink()
    await run_with_sink(
        [{"name": "seat", "ensemble": "child", "timeout_seconds": 1}],
        sink,
        children={"child": [{"name": "slow", "script": "sleep 5"}]},
    )
    ends = sink.ends()
    seat_s, seat_status = ends[("seat",)]
    assert seat_status == "failed"
    assert 1.0 <= seat_s < 3.0
    assert ends[("seat", "slow")][1] == "cancelled"


@pytest.mark.asyncio
async def test_a_node_that_raises_is_timed_and_reported_failed() -> None:
    """Not a script exit code: the child ensemble does not exist, so the
    node raises inside the engine and goes through the failure handler."""
    sink = RecordingSink()
    await run_with_sink([{"name": "lost", "ensemble": "no-such-ensemble"}], sink)
    seconds, status = sink.ends()[("lost",)]
    assert status == "failed"
    assert seconds >= 0


@pytest.mark.asyncio
async def test_a_cancelled_run_reports_the_open_node_as_cancelled() -> None:
    sink = RecordingSink()
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        path = make_project(proj, [{"name": "slow", "script": "sleep 5"}])
        config = EnsembleLoader().load_from_file(str(path))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        executor.attach_node_sink(sink)
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            task = asyncio.ensure_future(executor.execute(config, "go"))
            while ("slow",) not in sink.starts():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    seconds, status = sink.ends()[("slow",)]
    assert status == "cancelled"
    assert seconds < 3.0


# The fields that already differ between two PLAIN runs of the same ensemble
# on main: wall-clock stamps, and the resource monitor's whole output (its
# phase times and its cpu and memory samples, which vary with machine load).
# Each is dropped by name, at any depth (child results arrive as JSON strings
# and are parsed first); nothing else is masked.
_DIFFERS_BETWEEN_PLAIN_RUNS = frozenset(
    {
        "started_at",  # metadata
        "completed_at",  # metadata
        "duration",  # metadata, e.g. "0.12s"
        "adaptive_resource_management",  # metadata: monitor times and samples
    }
)


def _comparable(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return _comparable(json.loads(value))
        except ValueError:
            return value
    if isinstance(value, dict):
        return {
            key: _comparable(item)
            for key, item in value.items()
            if key not in _DIFFERS_BETWEEN_PLAIN_RUNS
        }
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    return value


@pytest.mark.asyncio
async def test_results_are_the_same_with_and_without_a_sink() -> None:
    """A sink changes nothing a run produces: node results, the dependency
    record a downstream script receives (``cat`` echoes its stdin), a loop's
    response and the run metadata are equal with and without one."""
    agents: list[dict[str, Any]] = [
        {"name": "first", "script": "echo ok"},
        {"name": "seat", "ensemble": "child", "depends_on": ["first"]},
        {"name": "echo_deps", "script": "cat", "depends_on": ["seat"]},
        {
            "name": "round",
            "loop": {"body": "attempt", "until": "${ok}", "max_iterations": 2},
        },
    ]
    children = {
        "child": [{"name": "inner", "script": "echo ok"}],
        "attempt": [{"name": "work", "script": "echo '{\"ok\": true}'"}],
    }
    plain = await run_with_sink(agents, None, children)
    watched = await run_with_sink(agents, RecordingSink(), children)

    assert _comparable(watched["results"]) == _comparable(plain["results"])
    assert _comparable(watched["metadata"]) == _comparable(plain["metadata"])
    assert "dependencies" in plain["results"]["echo_deps"]["response"]
    for result in (plain, watched):
        dumped = json.dumps(result)
        assert "elapsed" not in dumped
        assert '"event"' not in dumped


@pytest.mark.asyncio
async def test_the_semaphore_wait_is_outside_a_nodes_span() -> None:
    """Two nodes under a limit of one: the second node's span is its own
    work, and its start is reported when it actually starts."""
    sink = RecordingSink()
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        path = make_project(
            proj,
            [
                {"name": "a", "script": f"sleep {SLEEP_S}; echo ok"},
                {"name": "b", "script": f"sleep {SLEEP_S}; echo ok"},
            ],
        )
        config = EnsembleLoader().load_from_file(str(path))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        executor.set_max_concurrent_agents(1)
        executor.attach_node_sink(sink)
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            await executor.execute(config, "go")
    order = [(kind, path[0]) for kind, path, _, _ in sink.events]
    first = order[0][1]
    second = [name for kind, name in order if kind == "start"][1]
    # the second starts after the first ended: it was really queued
    assert order.index(("end", first)) < order.index(("start", second))
    assert sink.ends()[(second,)][0] < 2 * SLEEP_S
