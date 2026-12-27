"""The list of scripts: what a run would find, under the name a run takes."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import llm_orc
from llm_orc.core.config.config_manager import (
    ConfigurationManager,
    resolve_global_config_dir,
)
from llm_orc.core.execution.scripting.resolver import ScriptResolver
from llm_orc.services.handlers.script_handler import ScriptHandler


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("print('x')\n")
    return path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    (root / ".llm-orc" / "scripts").mkdir(parents=True)
    monkeypatch.chdir(root)
    monkeypatch.delenv("LLM_ORC_TEST_PRIMITIVES_DIR", raising=False)
    return root


def _handler(project: Path) -> ScriptHandler:
    return ScriptHandler(
        project_path=project,
        config_manager=ConfigurationManager(project_dir=project, provision=False),
    )


async def _rows(project: Path, **arguments: Any) -> dict[str, dict[str, Any]]:
    listed = (await _handler(project).list_scripts(arguments))["scripts"]
    names = [row["name"] for row in listed]
    assert len(names) == len(set(names)), names
    return {row["name"]: row for row in listed}


def _own(rows: dict[str, dict[str, Any]]) -> set[str]:
    """The names listed, the installed package's primitives apart."""
    package = str(Path(llm_orc.__file__).parent)
    return {n for n, row in rows.items() if not row["path"].startswith(package)}


class TestWhatIsListed:
    async def test_files_only_in_any_folder_under_each_ending(
        self, project: Path
    ) -> None:
        scripts = project / ".llm-orc" / "scripts"
        wanted = ["a.py", "b/c.sh", "b/d/e.bash", "b/f.js", "b/g.rb"]
        for name in wanted:
            _write(scripts / name)
        _write(scripts / "notes.txt")
        _write(scripts / "__init__.py")
        _write(scripts / "__private" / "x.py")
        (scripts / "folder.py").mkdir()

        rows = await _rows(project)

        assert _own(rows) == set(wanted)
        assert (rows["b/d/e.bash"]["category"], rows["a.py"]["category"]) == (
            "b/d",
            "",
        )

    async def test_a_linked_folder_is_not_walked_and_a_linked_script_is_listed(
        self, project: Path
    ) -> None:
        scripts = project / ".llm-orc" / "scripts"
        elsewhere = _write(project / "elsewhere" / "x.py")
        (scripts / "linked").symlink_to(elsewhere.parent)
        (scripts / "one.py").symlink_to(elsewhere)

        assert _own(await _rows(project)) == {"one.py"}

    async def test_each_tier_says_where_its_file_is(
        self,
        project: Path,
        monkeypatch: pytest.MonkeyPatch,
        packaged_serving_project: Path,
        tmp_path: Path,
    ) -> None:
        _write(project / ".llm-orc" / "scripts" / "p.py")
        _write(resolve_global_config_dir() / "scripts" / "g.py")
        _write(project / "llm-orchestra-library" / "scripts" / "l.py")
        _write(project / "llm-orchestra-library" / "primitives" / "python" / "q.py")
        _write(packaged_serving_project / "scripts" / "s.py")
        _write(tmp_path / "test-primitives" / "t.py")
        monkeypatch.setenv(
            "LLM_ORC_TEST_PRIMITIVES_DIR", str(tmp_path / "test-primitives")
        )

        rows = await _rows(project)

        scopes = {name: rows[name]["scope"] for name in _own(rows)}
        # The fixture's packaged tier holds serving scripts of its own.
        assert {n: s for n, s in scopes.items() if "/" not in n} == {
            "p.py": "project",
            "g.py": "global",
            "l.py": "library",
            "s.py": "packaged",
            "t.py": "packaged",
        }
        assert rows["primitives/file_ops/read_file.py"]["scope"] == "packaged"

    async def test_a_name_a_run_finds_outside_the_scripts_folders_is_left_out(
        self, project: Path
    ) -> None:
        _write(project / ".llm-orc" / "tools" / "x.py")
        _write(resolve_global_config_dir() / "scripts" / "tools" / "x.py")

        assert _own(await _rows(project)) == set()

    async def test_each_spelling_shows_the_file_a_run_finds_for_it(
        self, project: Path
    ) -> None:
        mine = _write(project / ".llm-orc" / "scripts" / "a_b" / "x.py")
        _write(resolve_global_config_dir() / "scripts" / "a-b" / "x.py")

        rows = await _rows(project)

        assert rows["a-b/x.py"]["path"] == rows["a_b/x.py"]["path"] == str(mine)
        assert rows["a-b/x.py"]["scope"] == "project"

    async def test_category_keeps_the_names_under_that_folder(
        self, project: Path
    ) -> None:
        for name in ("cat/a.py", "cat/sub/b.py", "cathedral/c.py"):
            _write(project / ".llm-orc" / "scripts" / name)

        rows = await _rows(project, category="cat")

        assert set(rows) == {"cat/a.py", "cat/sub/b.py"}


def _calls(monkeypatch: pytest.MonkeyPatch, run: Callable[[], object]) -> int:
    """How many times ``run`` asks the file system about a path."""
    made = 0

    def counting(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            nonlocal made
            made += 1
            return real(*args, **kwargs)

        return call

    with monkeypatch.context() as patch:
        for name in ("stat", "lstat", "scandir"):
            patch.setattr(os, name, counting(getattr(os, name)))
        run()
    return made


class TestCost:
    def test_a_listing_costs_each_script_the_same(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folders_worked_out = 0
        asked = "llm_orc.core.execution.scripting.resolver.resolve_global_config_dir"

        def counted() -> Path:
            nonlocal folders_worked_out
            folders_worked_out += 1
            return resolve_global_config_dir()

        handler = _handler(project)
        made: list[int] = []
        written = 0
        for total in (10, 100, 200):
            while written < total:
                _write(project / ".llm-orc" / "scripts" / "c" / f"s{written}.py")
                written += 1
            monkeypatch.setattr(asked, counted)
            made.append(
                _calls(monkeypatch, lambda: asyncio.run(handler.list_scripts({})))
            )

        assert (made[1] - made[0]) / 90 == (made[2] - made[1]) / 100
        assert folders_worked_out == 3

    def test_one_lookup_does_not_grow_with_the_number_of_scripts(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def lookup() -> object:
            return ScriptResolver().resolve_and_classify("c/s0.py")

        _write(project / ".llm-orc" / "scripts" / "c" / "s0.py")
        few = _calls(monkeypatch, lookup)
        for number in range(1, 200):
            _write(project / ".llm-orc" / "scripts" / "c" / f"s{number}.py")

        assert _calls(monkeypatch, lookup) == few

    def test_the_walk_up_costs_one_look_a_folder(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(project / ".llm-orc" / "scripts" / "x.py")
        made: list[int] = []
        for depth in (2, 22, 42):
            below = project.joinpath(*["d"] * depth)
            below.mkdir(parents=True, exist_ok=True)
            monkeypatch.chdir(below)
            made.append(
                _calls(
                    monkeypatch, lambda: ScriptResolver().resolve_and_classify("x.py")
                )
            )

        assert [made[1] - made[0], made[2] - made[1]] == [20, 20]
