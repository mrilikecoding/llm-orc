"""Delete and cleanup, in folders and over runs that are not whole."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

from llm_orc.services.handlers.artifact_handler import ArtifactHandler
from llm_orc.services.handlers.scope import NotFoundInScopeError
from tests.unit.services.handlers.saved_runs import (
    FIRST,
    SECOND,
    artifacts,
    handler,
    save,
    touching,
)

__all__ = ["artifacts", "handler"]


def _age(folder: Path, days: float) -> None:
    then = time.time() - days * 24 * 60 * 60
    os.utime(folder, (then, then))


async def _cleanup(handler: ArtifactHandler, **arguments: Any) -> list[str]:
    result = await handler.cleanup_artifacts(arguments)
    return sorted(result["would_delete" if result["dry_run"] else "deleted"])


def _tree(artifacts: Path) -> list[Path]:
    """One run of each kind, all old, and folders that are no run."""
    runs = [
        save(artifacts, f"top/{FIRST}"),
        save(artifacts, f"grp/{FIRST}"),
        save(artifacts, f"grp/nested/{FIRST}"),
        save(artifacts, f"grp/nested/{SECOND}", "{"),
        save(artifacts, f"grp/deep/below/{FIRST}", False),
        save(artifacts, "grp/other/abc123"),
    ]
    (artifacts / "grp" / "notes").mkdir()
    (artifacts / "grp" / "nested" / "latest").symlink_to(SECOND)
    for folder in [*runs, artifacts / "grp" / "notes"]:
        _age(folder, 60)
    return runs


@pytest.mark.parametrize(
    ("ensemble_name", "expected"),
    [
        (
            None,
            [
                f"grp/{FIRST}",
                f"grp/deep/below/{FIRST}",
                f"grp/nested/{FIRST}",
                f"grp/nested/{SECOND}",
                "grp/other/abc123",
                f"top/{FIRST}",
            ],
        ),
        ("top", [f"top/{FIRST}"]),
        ("grp", [f"grp/{FIRST}"]),
        ("grp/nested/", [f"grp/nested/{FIRST}", f"grp/nested/{SECOND}"]),
        ("grp/deep", []),
        ("grp/deep/below", [f"grp/deep/below/{FIRST}"]),
        ("never", []),
    ],
)
async def test_cleanup_names_each_run_by_its_whole_id(
    artifacts: Path,
    handler: ArtifactHandler,
    ensemble_name: str | None,
    expected: list[str],
) -> None:
    runs = _tree(artifacts)

    named = await _cleanup(handler, ensemble_name=ensemble_name)
    assert named == expected
    assert all(run.exists() for run in runs)

    deleted = await _cleanup(handler, ensemble_name=ensemble_name, dry_run=False)

    assert deleted == expected
    left = [str(run.relative_to(artifacts)) for run in runs if run.exists()]
    assert sorted([*left, *expected]) == sorted(
        str(run.relative_to(artifacts)) for run in runs
    )
    assert (artifacts / "grp" / "notes").exists()


async def test_cleanup_keeps_what_is_younger_than_the_age(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    _age(save(artifacts, f"grp/nested/{FIRST}"), 31)
    _age(save(artifacts, f"grp/nested/{SECOND}"), 29)

    assert await _cleanup(handler, dry_run=False) == [f"grp/nested/{FIRST}"]
    assert (artifacts / "grp" / "nested" / SECOND).exists()


@pytest.mark.parametrize(
    "run", [f"grp/nested/{FIRST}", f"grp/nested/{SECOND}", "grp/other/abc123"]
)
async def test_delete_takes_one_run_in_a_folder(
    artifacts: Path, handler: ArtifactHandler, run: str
) -> None:
    _tree(artifacts)

    result = await handler.delete_artifact({"artifact_id": run, "confirm": True})

    assert result == {"deleted": True, "artifact_id": run}
    assert not (artifacts / run).exists()


async def test_delete_takes_a_half_saved_run(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    _tree(artifacts)
    run = f"grp/deep/below/{FIRST}"

    await handler.delete_artifact({"artifact_id": run, "confirm": True})

    assert not (artifacts / run).exists()


@pytest.mark.parametrize(
    "name",
    [
        "grp",
        "grp/nested",
        "grp/deep",
        "grp/notes",
        "top/latest",
        f"grp/nested/{FIRST}/execution.json",
        f"holder/{SECOND}",
    ],
)
async def test_delete_takes_nothing_that_is_no_run(
    artifacts: Path, handler: ArtifactHandler, name: str
) -> None:
    runs = _tree(artifacts)
    # an ensemble whose own name is a timestamp
    runs.append(save(artifacts, f"holder/{SECOND}/{FIRST}"))

    with pytest.raises(NotFoundInScopeError, match="not found"):
        await handler.delete_artifact({"artifact_id": name, "confirm": True})

    assert all(run.exists() for run in runs)


@pytest.mark.parametrize("runs", [3, 40])
async def test_cleanup_looks_at_each_run_folder_and_opens_none(
    artifacts: Path, handler: ArtifactHandler, runs: int
) -> None:
    for number in range(runs):
        save(artifacts, f"grp/nested/20260101-100000-{number:03d}")

    with touching() as touched:
        await handler.cleanup_artifacts({})

    assert touched.records_opened == []
    assert len(touched.folders_scanned) == 3
    assert touched.stats <= 3 * runs + 10
