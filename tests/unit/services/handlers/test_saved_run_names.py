"""An ensemble's name with its folders, and what counts as a run."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_orc.core.execution.artifact_manager import ArtifactManager
from llm_orc.services.handlers.artifact_handler import ArtifactHandler
from tests.unit.services.handlers.saved_runs import (
    FIRST,
    SECOND,
    THIRD,
    artifacts,
    handler,
    save,
    touching,
)

__all__ = ["artifacts", "handler"]


def _names(artifacts: Path) -> list[str]:
    rows = ArtifactManager(artifacts_dir=artifacts).list_ensembles()
    return [row["name"] for row in rows]


def test_a_name_holds_its_folders(artifacts: Path) -> None:
    for name in ("top", "grp", "grp/nested", "grp/deep/below", "grp/top"):
        save(artifacts, f"{name}/{FIRST}")

    assert _names(artifacts) == [
        "grp",
        "grp/deep/below",
        "grp/nested",
        "grp/top",
        "top",
    ]


@pytest.mark.parametrize("name", ["latest", "analyze", "grp/latest", "grp/analyze"])
async def test_an_ensemble_may_be_named_like_a_door(
    artifacts: Path, handler: ArtifactHandler, name: str
) -> None:
    save(artifacts, f"{name}/{FIRST}")

    assert _names(artifacts) == [name]
    assert [row["id"] for row in await handler.read_artifacts(name)] == [FIRST]


def test_only_a_folder_with_a_record_is_a_run(artifacts: Path) -> None:
    save(artifacts, f"half/{FIRST}", False)
    save(artifacts, "other/abc123")
    (artifacts / "empty" / "nothing").mkdir(parents=True)

    assert _names(artifacts) == ["other"]


def test_nothing_is_listed_without_an_artifacts_folder(tmp_path: Path) -> None:
    assert _names(tmp_path / "missing") == []


def test_a_link_is_not_listed(artifacts: Path, tmp_path: Path) -> None:
    save(artifacts, f"grp/nested/{FIRST}")
    save(tmp_path / "outside", f"ens/{FIRST}")
    (artifacts / "inside").symlink_to(artifacts / "grp")
    (artifacts / "out").symlink_to(tmp_path / "outside")

    assert _names(artifacts) == ["grp/nested"]


async def test_the_artifacts_folder_may_be_a_link(
    artifacts: Path, handler: ArtifactHandler, tmp_path: Path
) -> None:
    artifacts.rmdir()
    save(tmp_path / "elsewhere", f"grp/nested/{FIRST}")
    artifacts.symlink_to(tmp_path / "elsewhere")

    assert _names(artifacts) == ["grp/nested"]
    assert len(await handler.read_artifacts("grp/nested")) == 1


@pytest.mark.parametrize("runs", [3, 40])
def test_listing_opens_no_record_and_stays_out_of_run_folders(
    artifacts: Path, runs: int
) -> None:
    for number in range(runs):
        folder = save(artifacts, f"grp/nested/2026010{1}-100000-{number:03d}")
        (folder / "deeper" / "still").mkdir(parents=True)

    with touching() as touched:
        ArtifactManager(artifacts_dir=artifacts).list_ensembles()

    assert touched.records_opened == []
    assert sorted(touched.folders_scanned) == [
        str(artifacts),
        str(artifacts / "grp"),
        str(artifacts / "grp" / "nested"),
    ]
    assert touched.stats <= runs + 5


async def test_runs_come_newest_first(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    for run in (SECOND, THIRD, FIRST):
        save(artifacts, f"grp/nested/{run}")

    rows = await handler.read_artifacts("grp/nested/")

    assert [row["id"] for row in rows] == [THIRD, SECOND, FIRST]


@pytest.mark.parametrize(
    "name",
    [
        "./grp/nested",
        "grp/./nested",
        "grp/../grp/nested",
        "../artifacts/grp/nested",
        "/grp/nested",
        "grp//nested",
        "x" * 300,
    ],
)
async def test_a_name_that_is_not_plain_folders_is_refused(
    artifacts: Path, handler: ArtifactHandler, name: str
) -> None:
    save(artifacts, f"grp/nested/{FIRST}")

    with pytest.raises(ValueError, match="not allowed"):
        await handler.read_artifacts(name)


@pytest.mark.parametrize(
    ("link", "target", "name"),
    [
        ("alias", "grp/nested", "alias"),
        ("above", "grp", "above/nested"),
    ],
)
async def test_a_link_anywhere_in_a_name_is_refused(
    artifacts: Path,
    handler: ArtifactHandler,
    link: str,
    target: str,
    name: str,
) -> None:
    save(artifacts, f"grp/nested/{FIRST}")
    (artifacts / link).symlink_to(artifacts / target)

    with pytest.raises(ValueError, match="it is a link"):
        await handler.read_artifacts(name)
    with pytest.raises(ValueError, match="it is a link"):
        await handler.read_artifact(name, FIRST)
    with pytest.raises(ValueError, match="it is a link"):
        await handler.delete_artifact(
            {"artifact_id": f"{name}/{FIRST}", "confirm": True}
        )
    assert (artifacts / "grp" / "nested" / FIRST).exists()


async def test_a_linked_run_is_refused_and_not_listed(
    artifacts: Path, handler: ArtifactHandler
) -> None:
    save(artifacts, f"grp/{FIRST}")
    (artifacts / "grp" / "latest").symlink_to(FIRST)
    (artifacts / "grp" / SECOND).symlink_to(artifacts / "grp" / FIRST)

    assert [row["id"] for row in await handler.read_artifacts("grp")] == [FIRST]
    with pytest.raises(ValueError, match="it is a link"):
        await handler.read_artifact("grp", SECOND)
