"""The profile list: the profiles a run can use, each with its file."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.services.handlers.profile_handler import ProfileHandler


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / "library"))
    directory = tmp_path / ".llm-orc" / "profiles"
    directory.mkdir(parents=True)
    return directory


@pytest.fixture
def handler(profiles: Path, tmp_path: Path) -> ProfileHandler:
    return ProfileHandler(ConfigurationManager(project_dir=tmp_path, provision=False))


async def _rows(handler: ProfileHandler, **arguments: Any) -> list[dict[str, Any]]:
    return list((await handler.list_profiles(arguments))["profiles"])


async def test_rows_a_run_cannot_use_are_left_out(
    handler: ProfileHandler, profiles: Path
) -> None:
    good = _write(profiles / "p.yaml", "name: p\nprovider: x\nmodel: m\n")
    _write(profiles / "several.yaml", "model_profiles:\n  a:\n    model: m\n")
    _write(profiles / "nameless.yaml", "provider: x\nmodel: m\n")
    _write(profiles / "broken.yaml", "name: [unclosed\n")

    assert await _rows(handler) == [
        {"name": "p", "provider": "x", "model": "m", "path": str(good)}
    ]


async def test_a_missing_provider_or_model_reads_unknown(
    handler: ProfileHandler, profiles: Path
) -> None:
    _write(profiles / "p.yaml", "name: p\n")

    [row] = await _rows(handler)

    assert (row["provider"], row["model"]) == ("unknown", "unknown")


@pytest.mark.parametrize(
    ("provider", "names"), [(None, ["p"]), ("", ["p"]), ("x", ["p"]), ("y", [])]
)
async def test_the_provider_filter(
    provider: str | None, names: list[str], handler: ProfileHandler, profiles: Path
) -> None:
    _write(profiles / "p.yaml", "name: p\nprovider: x\nmodel: m\n")

    rows = await _rows(handler, provider=provider)

    assert [row["name"] for row in rows] == names


async def test_without_a_project_the_global_profiles_are_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    manager = ConfigurationManager(provision=False)
    target = _write(
        manager.global_config_dir / "profiles" / "p.yaml", "name: p\nmodel: m\n"
    )

    rows = await _rows(ProfileHandler(manager))

    assert [(row["name"], row["path"]) for row in rows] == [("p", str(target))]


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Path]:
    """Every YAML file under the project opened from here on."""
    paths: list[Path] = []
    real = io.open

    def recording(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file).startswith(str(tmp_path)) and str(file).endswith(".yaml"):
            paths.append(Path(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", recording)
    monkeypatch.setattr("io.open", recording)
    return paths


@pytest.mark.parametrize("files", [3, 30])
async def test_a_list_opens_each_file_once_and_an_unchanged_one_none(
    files: int, handler: ProfileHandler, profiles: Path, opened: list[Path]
) -> None:
    written = [
        _write(profiles / f"p{i}.yaml", f"name: p{i}\nmodel: m\n") for i in range(files)
    ]
    opened.clear()

    await _rows(handler)
    assert sorted(opened) == sorted(written)

    opened.clear()
    await _rows(handler)
    assert opened == []


async def _paths(handler: ProfileHandler) -> dict[str, str]:
    return {row["name"]: row["path"] for row in await _rows(handler)}


async def test_a_local_override_names_its_own_file(
    handler: ProfileHandler, profiles: Path
) -> None:
    _write(profiles / "p.yaml", "name: p\nmodel: base\n")
    override = _write(profiles / "p.local.yaml", "name: p\nmodel: own\n")

    assert await _paths(handler) == {"p": str(override)}


async def test_a_later_write_moves_the_path(
    handler: ProfileHandler, profiles: Path
) -> None:
    config = _write(
        profiles.parent / "config.yaml", "model_profiles:\n  p:\n    model: m\n"
    )
    assert await _paths(handler) == {"p": str(config)}

    target = _write(profiles / "p.yaml", "name: p\nmodel: m\n")

    assert await _paths(handler) == {"p": str(target)}


async def test_a_profile_a_run_receives_carries_no_path(
    handler: ProfileHandler, profiles: Path
) -> None:
    _write(profiles / "p.yaml", "name: p\nmodel: m\n")

    await _rows(handler)

    profile = handler.config_manager.get_model_profile("p")
    assert profile == {"name": "p", "model": "m"}


async def test_a_run_layers_profiles_stay_out_of_the_shared_list(
    handler: ProfileHandler, profiles: Path, tmp_path: Path
) -> None:
    shared = _write(profiles / "p.yaml", "name: p\nmodel: m\n")
    await _rows(handler)
    layer = tmp_path / "run"
    own = _write(layer / "profiles" / "p.yaml", "name: p\nmodel: run\n")

    view = ProfileHandler(handler.config_manager.with_run_layer(layer))

    assert await _paths(view) == {"p": str(own)}
    assert await _paths(handler) == {"p": str(shared)}


async def test_a_list_looks_at_the_files_once(
    handler: ProfileHandler, profiles: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Twice would double the stats and could pair the profiles of one look
    with the paths of another."""
    _write(profiles / "p.yaml", "name: p\nmodel: m\n")
    looks: list[None] = []
    manager = handler.config_manager
    look = manager._get_profile_file_mtimes

    def counting() -> dict[str, float]:
        looks.append(None)
        return look()

    monkeypatch.setattr(manager, "_get_profile_file_mtimes", counting)

    await _rows(handler)

    assert len(looks) == 1


@pytest.mark.parametrize("files", [3, 30])
@pytest.mark.parametrize(
    ("operation", "arguments", "reads"),
    [("update_profile", {"changes": {}}, 2), ("delete_profile", {"confirm": True}, 0)],
)
async def test_a_change_to_a_file_reads_no_other_profile(
    operation: str,
    arguments: dict[str, Any],
    reads: int,
    files: int,
    handler: ProfileHandler,
    profiles: Path,
    opened: list[Path],
) -> None:
    for i in range(files):
        _write(profiles / f"p{i}.yaml", f"name: p{i}\nmodel: m\n")
    opened.clear()

    await getattr(handler, operation)({"name": "p0", **arguments})

    assert opened == [profiles / "p0.yaml"] * reads
