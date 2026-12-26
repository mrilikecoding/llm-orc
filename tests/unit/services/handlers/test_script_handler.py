"""ScriptHandler scope: a write goes to one folder, a read finds what a run does."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_orc.core.config.config_manager import (
    ConfigurationManager,
    resolve_global_config_dir,
)
from llm_orc.services.handlers.script_handler import ScriptHandler


def _handler(project: Path) -> ScriptHandler:
    return ScriptHandler(
        project_path=project,
        config_manager=ConfigurationManager(project_dir=project, provision=False),
    )


class TestScriptScope:
    async def test_global_scope_creates_under_global_scripts_dir(
        self, tmp_path: Path
    ) -> None:
        handler = _handler(tmp_path)
        expected = resolve_global_config_dir() / "scripts" / "util" / "shout.py"
        assert not expected.parent.exists()

        result = await handler.create_script(
            {"name": "util/shout.py", "scope": "global"}
        )

        assert result["scope"] == "global"
        assert Path(result["path"]) == expected
        assert not (tmp_path / ".llm-orc" / "scripts" / "util" / "shout.py").exists()

    async def test_default_scope_writes_project(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc").mkdir()
        handler = _handler(tmp_path)

        result = await handler.create_script({"name": "util/mine.py"})

        assert result["scope"] == "project"
        assert (
            Path(result["path"])
            == tmp_path / ".llm-orc" / "scripts" / "util" / "mine.py"
        )

    async def test_list_reports_scope_and_includes_global(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc").mkdir()
        handler = _handler(tmp_path)
        await handler.create_script({"name": "util/p.py"})
        await handler.create_script({"name": "util/g.py", "scope": "global"})

        listed = await handler.list_scripts({})

        by_name = {
            s["name"]: s["scope"] for s in listed["scripts"] if s["scope"] != "packaged"
        }
        assert by_name == {"util/p.py": "project", "util/g.py": "global"}

    async def test_get_and_test_find_global_script(self, tmp_path: Path) -> None:
        handler = _handler(tmp_path)
        await handler.create_script({"name": "util/g.py", "scope": "global"})

        got = await handler.get_script({"name": "util/g.py"})
        ran = await handler.test_script({"name": "util/g.py", "input": "ping"})

        assert (
            Path(got["path"])
            == resolve_global_config_dir() / "scripts" / "util" / "g.py"
        )
        assert ran["success"] is True
        assert json.loads(ran["stdout"])["input"] == "ping"

    async def test_project_shadows_global_on_read(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc").mkdir()
        handler = _handler(tmp_path)
        await handler.create_script({"name": "util/twin.py", "scope": "global"})
        await handler.create_script({"name": "util/twin.py"})

        got = await handler.get_script({"name": "util/twin.py"})

        assert (
            Path(got["path"]) == tmp_path / ".llm-orc" / "scripts" / "util" / "twin.py"
        )

    async def test_delete_with_wrong_scope_touches_nothing(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / ".llm-orc").mkdir()
        handler = _handler(tmp_path)
        created = await handler.create_script({"name": "util/keep.py"})

        with pytest.raises(ValueError, match=r"not in scope 'global'.*project tier"):
            await handler.delete_script(
                {
                    "name": "util/keep.py",
                    "confirm": True,
                    "scope": "global",
                }
            )

        assert Path(created["path"]).exists()

    async def test_omitted_scope_never_deletes_a_global_only_script(
        self, tmp_path: Path
    ) -> None:
        handler = _handler(tmp_path)
        created = await handler.create_script(
            {"name": "util/only-global.py", "scope": "global"}
        )

        with pytest.raises(ValueError, match=r"not in scope 'project'.*global tier"):
            await handler.delete_script(
                {"name": "util/only-global.py", "confirm": True}
            )

        assert Path(created["path"]).exists()

    async def test_global_scope_without_config_manager_is_an_error(
        self, tmp_path: Path
    ) -> None:
        handler = ScriptHandler(project_path=tmp_path)

        with pytest.raises(ValueError, match="global"):
            await handler.create_script({"name": "util/x.py", "scope": "global"})

    async def test_project_scope_without_project_dir_errors_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        handler = _handler(tmp_path)  # no .llm-orc created

        with pytest.raises(ValueError, match=r"No project directory.*scope: global"):
            await handler.create_script({"name": "util/orphan.py"})

        expected = resolve_global_config_dir() / "scripts" / "util" / "orphan.py"
        assert not expected.exists()

    async def test_omitted_scope_without_project_dir_never_deletes_global(
        self, tmp_path: Path
    ) -> None:
        handler = _handler(tmp_path)  # no .llm-orc created
        created = await handler.create_script(
            {"name": "util/only-global.py", "scope": "global"}
        )

        with pytest.raises(ValueError, match=r"not in scope 'project'.*global tier"):
            await handler.delete_script(
                {"name": "util/only-global.py", "confirm": True}
            )

        assert Path(created["path"]).exists()

    async def test_reads_and_writes_share_the_project_dir_from_a_subdirectory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".llm-orc").mkdir()
        sub = tmp_path / "sub"
        sub.mkdir()
        monkeypatch.chdir(sub)
        handler = ScriptHandler(config_manager=ConfigurationManager(provision=False))

        created = await handler.create_script({"name": "util/w.py"})
        listed = await handler.list_scripts({})
        got = await handler.get_script({"name": "util/w.py"})

        assert (
            Path(created["path"]) == tmp_path / ".llm-orc" / "scripts" / "util" / "w.py"
        )
        names = [s["name"] for s in listed["scripts"] if s["scope"] != "packaged"]
        assert names == ["util/w.py"]
        assert Path(got["path"]) == Path(created["path"])
