"""The serve's per-turn node-times file (#183, slice A).

Rows are appended to ``node-times.jsonl`` as nodes start and end, so a turn
that is cancelled or hangs still leaves every finished node and the open one.
The numbers come from the engine's node events; nothing here reads them back.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.web.serving.node_times import TurnNodeTimes, _NodeTimesFile
from llm_orc.web.serving.turn_trace import emit_turn_trace
from tests.unit.core.execution.test_node_events import SLEEP_S, make_project


def read_rows(root: Path) -> list[dict[str, Any]]:
    text = (root / "node-times.jsonl").read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = [json.loads(line) for line in text.splitlines()]
    return rows


async def run_turn(
    root: Path,
    agents: list[dict[str, Any]],
    children: dict[str, list[dict[str, Any]]] | None = None,
    cancel_when_open: str | None = None,
) -> tuple[TurnNodeTimes, dict[str, Any] | None]:
    """Run ``agents`` through ``TurnNodeTimes.run``, the serve's wrapper."""
    times = TurnNodeTimes(root)
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        path = make_project(proj, agents, children)
        config = EnsembleLoader().load_from_file(str(path))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            if cancel_when_open is None:
                return times, await times.run(executor, config, "go")
            task = asyncio.ensure_future(times.run(executor, config, "go"))
            while True:
                await asyncio.sleep(0.01)
                rows = read_rows(root) if (root / "node-times.jsonl").exists() else []
                if any(r["path"] == [cancel_when_open] for r in rows):
                    break
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    return times, None


@pytest.mark.asyncio
async def test_a_finished_nodes_end_row_is_on_disk_before_the_turn_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second node reads the file while the turn is still running (a
    script ref containing ``/`` is a file path, so the path rides an env var)."""
    monkeypatch.setenv("NODE_TIMES_FILE", str(tmp_path / "node-times.jsonl"))
    _, result = await run_turn(
        tmp_path,
        [
            {"name": "first", "script": "echo ok"},
            {
                "name": "peek",
                "script": 'cat "$NODE_TIMES_FILE"',
                "depends_on": ["first"],
            },
        ],
    )
    assert result is not None
    seen = [json.loads(x) for x in result["results"]["peek"]["response"].splitlines()]
    events = [(r["event"], r["path"]) for r in seen if "path" in r]
    assert ("end", ["first"]) in events
    assert ("end", ["peek"]) not in events  # the peeking node is still open


@pytest.mark.asyncio
async def test_a_cancelled_turn_leaves_the_open_node_and_the_turn_end(
    tmp_path: Path,
) -> None:
    await run_turn(
        tmp_path,
        [{"name": "slow", "script": "sleep 5"}],
        cancel_when_open="slow",
    )
    rows = read_rows(tmp_path)
    assert [(r["event"], r["path"]) for r in rows] == [
        ("turn_start", []),
        ("start", ["slow"]),
        ("end", ["slow"]),
        ("turn_end", []),
    ]
    assert rows[2]["status"] == "cancelled"
    assert rows[3]["status"] == "cancelled"
    assert rows[3]["elapsed_s"] >= rows[2]["elapsed_s"]


@pytest.mark.asyncio
async def test_parallel_nodes_each_get_intact_rows(
    tmp_path: Path,
) -> None:
    names = [f"n{i}" for i in range(12)]
    await run_turn(tmp_path, [{"name": n, "script": "echo ok"} for n in names])
    rows = read_rows(tmp_path)
    assert len(rows) == 2 * len(names) + 2
    assert {r["turn"] for r in rows} == {rows[0]["turn"]}
    ended = {r["path"][0] for r in rows if r["event"] == "end"}
    assert ended == set(names)


@pytest.mark.asyncio
async def test_rows_carry_the_turn_id_and_a_monotonic_offset(tmp_path: Path) -> None:
    times, _ = await run_turn(
        tmp_path,
        [{"name": "slow", "script": f"sleep {SLEEP_S}; echo ok"}],
    )
    rows = read_rows(tmp_path)
    assert {r["turn"] for r in rows} == {times.turn_id}
    offsets = [r["t"] for r in rows]
    assert offsets == sorted(offsets)
    end = next(r for r in rows if r["event"] == "end")
    assert end["elapsed_s"] >= SLEEP_S
    assert end["status"] == "success"
    turn_end = rows[-1]
    assert turn_end["event"] == "turn_end"
    assert turn_end["status"] == "completed"


@pytest.mark.asyncio
async def test_only_the_turn_start_row_carries_a_wall_clock_ts(
    tmp_path: Path,
) -> None:
    """A reader of an unmatched start ages it as ``ts + t``."""
    await run_turn(tmp_path, [{"name": "a", "script": "echo ok"}])
    rows = read_rows(tmp_path)
    ts = datetime.strptime(rows[0]["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert abs((datetime.now(UTC) - ts).total_seconds()) < 5
    assert all("ts" not in row for row in rows[1:])


@pytest.mark.asyncio
async def test_a_write_that_raises_does_not_change_the_runs_result(
    tmp_path: Path,
) -> None:
    with patch.object(_NodeTimesFile, "_append", side_effect=ValueError("boom")):
        _, result = await run_turn(tmp_path, [{"name": "a", "script": "echo ok"}])
    assert result is not None
    assert result["results"]["a"]["status"] == "success"


@pytest.mark.asyncio
async def test_a_write_that_raises_does_not_mask_the_runs_own_exception(
    tmp_path: Path,
) -> None:
    times = TurnNodeTimes(tmp_path)
    executor = Mock()
    executor.execute = AsyncMock(side_effect=RuntimeError("the run broke"))
    with patch.object(_NodeTimesFile, "_append", side_effect=ValueError("boom")):
        with pytest.raises(RuntimeError, match="the run broke"):
            await times.run(executor, Mock(), "go")


@pytest.mark.asyncio
async def test_the_turns_row_carries_the_same_turn_id(tmp_path: Path) -> None:
    times, result = await run_turn(tmp_path, [{"name": "a", "script": "echo ok"}])
    assert result is not None
    emit_turn_trace("root", result, tmp_path, turn_id=times.turn_id)
    row = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[-1])
    assert row["turn"] == times.turn_id
    assert "elapsed_s" not in json.dumps(row)


def test_without_a_turn_id_the_turns_row_is_unchanged(tmp_path: Path) -> None:
    emit_turn_trace("root", {"results": {}}, tmp_path)
    row = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[-1])
    assert "turn" not in row
    assert not (tmp_path / "node-times.jsonl").exists()


def test_a_replayed_node_has_memo_hit_on_its_end_row_only(tmp_path: Path) -> None:
    sink = _NodeTimesFile(tmp_path / "node-times.jsonl", "turn")
    sink.start(("hit",))
    sink.memo_hit(("hit",))
    sink.end(("hit",), 0.001, "success")
    sink.start(("ran",))
    sink.end(("ran",), 2.0, "success")
    rows = read_rows(tmp_path)
    ends = {tuple(r["path"]): r for r in rows if r["event"] == "end"}
    assert ends[("hit",)]["memo_hit"] is True
    assert "memo_hit" not in ends[("ran",)]
    assert all("memo_hit" not in r for r in rows if r["event"] != "end")
