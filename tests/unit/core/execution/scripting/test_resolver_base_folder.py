"""The folder a script's name starts from, and what a bare name means."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_orc.core.execution.scripting.resolver import (
    ScriptNotFoundError,
    ScriptResolver,
)


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("print('x')\n")
    return path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    (root / ".llm-orc").mkdir(parents=True)
    below = root / "sub" / "deeper"
    below.mkdir(parents=True)
    monkeypatch.chdir(below)
    return root


class TestTheProjectsFolder:
    def test_a_subfolder_finds_the_projects_script(self, project: Path) -> None:
        script = _write(project / ".llm-orc" / "scripts" / "cat" / "who.py")

        assert ScriptResolver().resolve_script_path("cat/who.py") == str(script)

    def test_a_script_beside_the_caller_is_not_picked(self, project: Path) -> None:
        _write(project / "sub" / "deeper" / "cat" / "who.py")

        with pytest.raises(ScriptNotFoundError):
            ScriptResolver().resolve_script_path("cat/who.py")

    def test_a_given_project_wins_with_no_walk(self, project: Path) -> None:
        _write(project / ".llm-orc" / "scripts" / "cat" / "who.py")
        given = project.parent / "given"
        script = _write(given / "cat" / "who.py")

        found = ScriptResolver(project_dir=given).resolve_script_path("cat/who.py")

        assert found == str(script)

    def test_with_no_project_above_names_start_here(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script = _write(tmp_path / "plain" / "cat" / "who.py")
        monkeypatch.chdir(tmp_path / "plain")

        assert ScriptResolver().resolve_script_path("cat/who.py") == str(script)


class TestBareNames:
    def test_a_file_at_the_projects_top_is_given_as_its_full_path(
        self, project: Path
    ) -> None:
        script = _write(project / "bareword")

        assert ScriptResolver().resolve_and_classify("bareword") == (str(script), True)

    def test_a_file_beside_the_caller_is_shell_text(self, project: Path) -> None:
        _write(project / "sub" / "deeper" / "bareword")

        assert ScriptResolver().resolve_and_classify("bareword") == ("bareword", False)

    def test_a_folder_at_the_projects_top_is_classed_as_a_file(
        self, project: Path
    ) -> None:
        (project / "folder").mkdir()

        resolved = ScriptResolver().resolve_and_classify("folder")

        assert resolved == (str(project / "folder"), True)

    @pytest.mark.parametrize("text", ["", "x" * 4000], ids=["empty", "long"])
    def test_an_empty_or_over_long_bare_text_stays_text(
        self, project: Path, text: str
    ) -> None:
        assert ScriptResolver().resolve_and_classify(text) == (text, False)


class TestOtherBases:
    def test_a_folder_below_a_home_that_holds_llm_orc(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "home"
        script = _write(home / ".llm-orc" / "scripts" / "cat" / "who.py")
        below = home / "work" / "thing"
        below.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.chdir(below)

        assert ScriptResolver().resolve_script_path("cat/who.py") == str(script)

    def test_a_runs_own_scripts_come_before_the_projects(self, project: Path) -> None:
        _write(project / ".llm-orc" / "scripts" / "cat" / "who.py")
        shipped = _write(project.parent / "run" / "scripts" / "cat" / "who.py")

        resolver = ScriptResolver(run_dir=project.parent / "run")

        assert resolver.resolve_script_path("cat/who.py") == str(shipped)

    def test_the_dot_folder_given_as_the_project(self, project: Path) -> None:
        """The coding endpoint's project is ``.llm-orc`` itself."""
        script = _write(project / ".llm-orc" / "scripts" / "cat" / "who.py")
        resolver = ScriptResolver(project_dir=project / ".llm-orc")

        assert resolver.resolve_script_path("scripts/cat/who.py") == str(script)
