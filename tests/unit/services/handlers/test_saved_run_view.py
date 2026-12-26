"""What a caller sees of a saved record, whole or damaged."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pytest

from llm_orc.services.handlers.artifact_handler import ArtifactHandler
from llm_orc.services.handlers.scope import NotFoundInScopeError
from tests.unit.services.handlers.saved_runs import (
    FIRST,
    SECOND,
    THIRD,
    artifacts,
    handler,
    read_zone,
    save,
    touching,
)

__all__ = ["artifacts", "handler", "read_zone"]

_DAMAGED = ['{"status": "compl', "[1, 2]", "null", ""]


def _moment(text: str) -> datetime.datetime:
    moment = datetime.datetime.fromisoformat(text)
    assert moment.tzinfo is not None, text
    return moment


async def _seen(
    artifacts: Path, handler: ArtifactHandler, record: Any, run: str = FIRST
) -> dict[str, Any]:
    save(artifacts, f"grp/nested/{run}", record)
    return await handler.read_artifact("grp/nested", run)


async def test_the_five_fields_are_filled_and_nothing_is_taken_away(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    record = {
        "ensemble": "nested",
        "status": "completed",
        "input": "hi",
        "metadata": {"started_at": 1700000000.5, "duration": "1.50s"},
        "results": {},
    }

    seen = await _seen(artifacts, handler, record)

    assert {key: seen[key] for key in record} == record
    assert seen["id"] == FIRST
    assert seen["artifact_id"] == f"grp/nested/{FIRST}"
    assert _moment(seen["timestamp"]).timestamp() == 1700000000.5
    assert seen["duration"] == "1.50s"
    assert seen["agents"] == []


async def test_each_kind_of_agent_result(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    record = {
        "results": {
            "ok": {"status": "success", "response": "said"},
            "bad": {"status": "failed", "response": "", "error": "broke"},
            "silent": {"status": "failed", "response": "partly"},
            "out": {"status": "skipped", "response": None},
            "held": {"status": "suspended", "response": None},
            "fan": {"status": "partial", "response": ["a", None]},
            "raw": "no mapping",
            "none": None,
        }
    }

    seen = await _seen(artifacts, handler, record)

    assert seen["agents"] == [
        {"name": "ok", "status": "success", "result": "said"},
        {"name": "bad", "status": "failed", "error": "broke"},
        {"name": "silent", "status": "failed", "result": "partly"},
        {"name": "out", "status": "skipped", "result": None},
        {"name": "held", "status": "suspended", "result": None},
        {"name": "fan", "status": "partial", "result": ["a", None]},
        {"name": "raw", "status": None, "result": "no mapping"},
        {"name": "none", "status": None, "result": None},
    ]


async def test_a_record_with_agents_and_no_results(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    record = {"agents": [{"name": "a", "status": "success", "result": "said"}, 3]}

    seen = await _seen(artifacts, handler, record)

    assert seen["agents"] == [{"name": "a", "status": "success", "result": "said"}]


@pytest.mark.parametrize(
    ("record", "given"),
    [
        (
            {"metadata": {"started_at": 1772600767.5}},
            "2026-03-04T10:36:07.500000+05:30",
        ),
        (
            {"timestamp": "2026-03-04T05:06:07.500000-03:00"},
            "2026-03-04T13:36:07.500000+05:30",
        ),
        (
            {"timestamp": "2026-03-04T05:06:07.500000"},
            "2026-03-04T05:06:07.500000",
        ),
    ],
    ids=["epoch", "with an offset", "without an offset"],
)
async def test_a_time_has_a_zone_only_when_one_was_saved(
    artifacts: Path,
    handler: ArtifactHandler,
    read_zone: None,
    record: dict[str, Any],
    given: str,
) -> None:
    seen = await _seen(artifacts, handler, record)
    [row] = await handler.read_artifacts("grp/nested")

    assert seen["timestamp"] == row["timestamp"] == given


@pytest.mark.parametrize(
    "metadata", [None, "none", {"started_at": "yesterday"}, {"started_at": 1e30}]
)
async def test_a_record_with_no_usable_time_takes_it_from_the_run_id(
    artifacts: Path, handler: ArtifactHandler, read_zone: None, metadata: Any
) -> None:
    seen = await _seen(artifacts, handler, {"metadata": metadata})

    assert seen["timestamp"] == "2026-01-01T10:00:00"


async def test_an_id_in_another_format_has_no_time_to_give(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    seen = await _seen(artifacts, handler, {}, run="2025-01-15-120000")

    assert seen["timestamp"] is None


@pytest.mark.parametrize("text", _DAMAGED)
async def test_a_damaged_run_is_listed_and_refused_by_name(
    artifacts: Path, handler: ArtifactHandler, read_zone: None, text: str
) -> None:
    save(artifacts, f"grp/nested/{FIRST}", text)

    [row] = await handler.read_artifacts("grp/nested")

    assert row["status"] == "unreadable"
    assert row["artifact_id"] == f"grp/nested/{FIRST}"
    assert row["timestamp"] == "2026-01-01T10:00:00"
    with pytest.raises(ValueError, match=f"grp/nested/{FIRST}.*damaged"):
        await handler.read_artifact("grp/nested", FIRST)


async def test_latest_is_the_newest_run_that_can_be_read(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    save(artifacts, f"top/{FIRST}")
    save(artifacts, f"top/{SECOND}")
    save(artifacts, f"top/{THIRD}", "{")
    (artifacts / "top" / "latest").symlink_to("20200101-000000-000")

    assert (await handler.read_artifact("top", "latest"))["id"] == SECOND


async def test_latest_of_no_runs_and_of_damaged_runs_say_so_differently(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    save(artifacts, f"damaged/{FIRST}", "{")
    save(artifacts, f"half/{FIRST}", False)

    for name in ("half", "never", "grp/never"):
        with pytest.raises(NotFoundInScopeError, match=name):
            await handler.read_artifact(name, "latest")
    with pytest.raises(ValueError, match="damaged") as refused:
        await handler.read_artifact("damaged", "latest")
    assert not isinstance(refused.value, NotFoundInScopeError)


@pytest.mark.parametrize(
    ("name", "run"), [("top", SECOND), ("top", "nested"), ("never", FIRST)]
)
async def test_what_is_no_run_is_not_found(
    artifacts: Path, handler: ArtifactHandler, name: str, run: str
) -> None:
    save(artifacts, f"top/{FIRST}")
    save(artifacts, f"top/nested/{FIRST}")

    with pytest.raises(NotFoundInScopeError, match=f"{name}/{run}"):
        await handler.read_artifact(name, run)


async def test_metrics_leave_damaged_runs_out(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    from llm_orc.services.handlers.resource_handler import ResourceHandler

    save(artifacts, f"top/{FIRST}")
    save(artifacts, f"top/{SECOND}", "{")
    resources = ResourceHandler(
        config_manager=None,  # type: ignore[arg-type]
        ensemble_loader=None,  # type: ignore[arg-type]
        artifacts=handler,
    )

    assert (await resources.read_metrics("top"))["total_executions"] == 1


@pytest.mark.parametrize("runs", [3, 40])
async def test_each_read_opens_only_the_records_it_needs(
    artifacts: Path, handler: ArtifactHandler, runs: int
) -> None:
    ids = [f"20260101-100000-{number:03d}" for number in range(runs)]
    for run in ids:
        save(artifacts, f"grp/nested/{run}")

    with touching() as listed:
        await handler.read_artifacts("grp/nested")
    with touching() as newest:
        await handler.read_artifact("grp/nested", "latest")
    with touching() as named:
        await handler.read_artifact("grp/nested", ids[0])

    assert len(listed.records_opened) == len(set(listed.records_opened)) == runs
    assert len(newest.records_opened) == 1
    assert len(named.records_opened) == 1
    assert named.folders_scanned == []

    save(artifacts, f"grp/nested/{SECOND}", "{")
    with touching() as past_damage:
        await handler.read_artifact("grp/nested", "latest")
    assert len(past_damage.records_opened) == 2
