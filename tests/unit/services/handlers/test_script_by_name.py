"""One script by the name a run takes: opened, tested, made and deleted."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_orc.core.config.config_manager import (
    ConfigurationManager,
    resolve_global_config_dir,
)
from llm_orc.core.execution.scripting.resolver import (
    ScriptNotFoundError,
    ScriptResolver,
)
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.services.handlers.scope import NotFoundInScopeError
from llm_orc.services.handlers.script_handler import ScriptHandler

_STDIN = "import sys\nsys.stdout.write(sys.stdin.read())\n"


def _write(path: Path, text: str = _STDIN) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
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


def _script(project: Path, name: str, text: str = _STDIN) -> Path:
    return _write(project / ".llm-orc" / "scripts" / name, text)


async def _test(project: Path, name: str, **arguments: Any) -> dict[str, Any]:
    return await _handler(project).test_script({"name": name, **arguments})


class TestWhatOpens:
    @pytest.mark.parametrize(
        "name",
        [
            "top.py",
            "cat/who.py",
            "a/b/deep.py",
            "scripts/cat/who.py",
            "cat/hy-phen.py",
            "cat//who.py",
            "test/test.py",
        ],
    )
    async def test_a_name_a_run_takes(self, project: Path, name: str) -> None:
        for file in ("top.py", "cat/who.py", "a/b/deep.py", "cat/hy_phen.py"):
            _script(project, file)
        _script(project, "test/test.py")

        opened = await _handler(project).get_script({"name": name})

        assert (opened["name"], opened["source"]) == (name, _STDIN)

    async def test_a_link_opens_what_it_points_at(self, project: Path) -> None:
        target = _write(project / "elsewhere.py")
        (project / ".llm-orc" / "scripts" / "link.py").symlink_to(target)

        opened = await _handler(project).get_script({"name": "link.py"})

        assert opened["source"] == _STDIN

    async def test_a_linked_folder_leading_outside_is_refused(
        self, project: Path
    ) -> None:
        _write(project / "elsewhere" / "x.py")
        (project / ".llm-orc" / "scripts" / "linked").symlink_to(project / "elsewhere")

        with pytest.raises(ValueError, match="outside"):
            await _handler(project).get_script({"name": "linked/x.py"})

    @pytest.mark.parametrize(
        "name",
        [
            "ABSOLUTE",
            "cat/../cat/who.py",
            "../outside.py",
            "__private.py",
            "cat/__who.py",
            "cat/who",
            "cat/who.py/",
            "cat/" + "a" * 4000 + ".py",
            "",
        ],
        ids=lambda name: name[:20] or "empty",
    )
    async def test_another_form_of_name_is_refused(
        self, project: Path, name: str
    ) -> None:
        script = _script(project, "cat/who.py")
        _script(project, "__private.py")
        _script(project, "cat/__who.py")
        if name == "ABSOLUTE":
            name = str(script)

        with pytest.raises(ValueError, match="not allowed|required") as refused:
            await _handler(project).test_script({"name": name})

        assert not isinstance(refused.value, NotFoundInScopeError)

    @pytest.mark.parametrize("name", ["nope.py", "cat/folder.py", "a\0.py"])
    async def test_what_is_not_there_names_where_the_search_started(
        self, project: Path, name: str
    ) -> None:
        (project / ".llm-orc" / "scripts" / "cat" / "folder.py").mkdir(parents=True)

        with pytest.raises(NotFoundInScopeError, match=str(project)):
            await _handler(project).get_script({"name": name})

    @pytest.mark.parametrize("door", ["get_script", "test_script", "delete_script"])
    async def test_every_door_words_not_found_one_way(
        self, project: Path, door: str
    ) -> None:
        call = getattr(_handler(project), door)

        with pytest.raises(NotFoundInScopeError) as refused:
            await call({"name": "cat/nope.py", "confirm": True})

        assert str(refused.value) == (
            f"Script not found: cat/nope.py (searched from {project})"
        )

    async def test_source_that_is_not_text_is_refused_plainly(
        self, project: Path
    ) -> None:
        _script(project, "bin.py").write_bytes(b"\xff\xfe\x00")

        with pytest.raises(ValueError, match="not UTF-8 text"):
            await _handler(project).get_script({"name": "bin.py"})


class TestWhatATestSends:
    @pytest.mark.parametrize(
        ("given", "sent"),
        [
            ("", ""),
            ("é\nline", "é\nline"),
            ('{"a":1 ,  "b":2}', '{"a": 1, "b": 2}'),
            ("[1,  2]", "[1, 2]"),
            ("3.50", "3.5"),
            ('"s"', '"s"'),
            ("null", "null"),
        ],
    )
    async def test_the_input_a_run_would_send(
        self, project: Path, given: str, sent: str
    ) -> None:
        _script(project, "in.py")

        answer = await _test(project, "in.py", input=given, parameters={"k": 1})

        assert json.loads(answer["stdout"]) == {
            "input": sent,
            "parameters": {"k": 1},
            "context": {},
        }

    async def test_a_later_agents_input_goes_as_it_is(self, project: Path) -> None:
        _script(project, "in.py")
        given = '{"agent_name": "a",  "input_data": "b", "dependencies": {"x": 1}}'

        answer = await _test(project, "in.py", input=given)

        assert answer["stdout"] == given


class TestWhatATestAnswers:
    @pytest.mark.parametrize(
        ("text", "stdout", "stderr", "code"),
        [
            ("print('{\"a\": 1}')", '{"a": 1}\n', "", 0),
            ("print('words')", "words\n", "", 0),
            ("", "", "", 0),
            ("print('half', end='')", "half", "", 0),
            ("import sys\nprint('out')\nsys.exit('err')", "out\n", "err\n", 1),
            ("import sys\nprint('warn', file=sys.stderr)", "", "warn\n", 0),
        ],
    )
    async def test_both_streams_and_the_exit_code(
        self, project: Path, text: str, stdout: str, stderr: str, code: int
    ) -> None:
        path = _script(project, "s.py", text)

        assert await _test(project, "s.py", input="x" * 3) == {
            "success": code == 0,
            "path": str(path),
            "stdout": stdout,
            "stderr": stderr,
            "return_code": code,
        }

    @pytest.mark.parametrize(
        ("text", "passed"),
        [
            ("print('words')", True),
            ("", True),
            ("print('[1, 2]')", True),
            ("print('{\"success\": true}')", True),
            ("print('{\"success\": false}')", False),
            ("print('{\"success\": null}')", False),
            ('print(\'{"error": "x"}\')', False),
            ("print('{\"success\": true}')\nraise SystemExit(3)", False),
        ],
    )
    async def test_the_verdict_is_a_runs(
        self, project: Path, text: str, passed: bool
    ) -> None:
        _script(project, "s.py", text)

        assert (await _test(project, "s.py"))["success"] is passed

    @pytest.mark.parametrize(
        ("text", "given"),
        [
            ("import sys\nsys.stdout.buffer.write(b'\\xff')", "x"),
            ("print(1)", "a\0b"),
            ("print(1)", "x" * 3_000_000),
            ("print(1)", '{"agent_name": 1, "input_data": 2}'),
        ],
        ids=["output-not-utf8", "nul", "too-big", "refused"],
    )
    async def test_what_cannot_be_started_or_read_is_the_error(
        self, project: Path, text: str, given: str
    ) -> None:
        path = _script(project, "s.py", text)

        answer = await _test(project, "s.py", input=given)

        assert (answer["success"], answer["path"]) == (False, str(path))
        assert answer["error"]

    async def test_a_script_imports_a_file_beside_it(self, project: Path) -> None:
        _script(project, "d/_helper.py", "WORD = 'beside'\n")
        _script(project, "d/s.py", "import _helper\nprint(_helper.WORD)\n")

        assert (await _test(project, "d/s.py"))["stdout"] == "beside\n"

    @pytest.mark.skipif(shutil.which("node") is None, reason="no node")
    async def test_a_node_script_runs_under_node(self, project: Path) -> None:
        _script(project, "s.js", "console.log('ran')\n")

        assert (await _test(project, "s.js"))["stdout"] == "ran\n"

    async def test_a_script_too_long_is_ended_with_its_children(
        self, project: Path
    ) -> None:
        limit = {"performance": {"execution": {"default_timeout": 1}}}
        _write(project / ".llm-orc" / "config.yaml", yaml.safe_dump(limit))
        pid_file = project / "child.pid"
        path = _script(
            project,
            "s.py",
            "import subprocess, time\n"
            "child = subprocess.Popen(['sleep', '30'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
            "time.sleep(30)\n",
        )

        answer = await _test(project, "s.py")

        assert answer == {
            "success": False,
            "path": str(path),
            "error": "Script timed out after 1 seconds",
        }
        child = int(pid_file.read_text())
        for _ in range(100):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        pytest.fail("the script's child is still running")


class TestMakingAndDeleting:
    @pytest.mark.parametrize("name", ["top.py", "new/deeper/s.py"])
    async def test_made_and_deleted_under_one_name(
        self, project: Path, name: str
    ) -> None:
        handler = _handler(project)

        made = await handler.create_script({"name": name})
        opened = await handler.get_script({"name": name})
        deleted = await handler.delete_script({"name": name, "confirm": True})

        assert made["path"] == opened["path"]
        assert deleted == {"deleted": True, "name": name, "path": made["path"]}
        with pytest.raises(NotFoundInScopeError):
            await handler.get_script({"name": name})

    @pytest.mark.parametrize("name", ["s", "s.sh", "a/../s.py", "__s.py"])
    async def test_a_name_that_would_not_open_is_not_made(
        self, project: Path, name: str
    ) -> None:
        with pytest.raises(ValueError, match="not allowed"):
            await _handler(project).create_script({"name": name})

        assert list((project / ".llm-orc" / "scripts").rglob("*.*")) == []

    async def test_a_parent_that_is_a_file_is_refused(self, project: Path) -> None:
        _script(project, "f")

        with pytest.raises(ValueError, match="not allowed"):
            await _handler(project).create_script({"name": "f/s.py"})

    async def test_a_shell_script_can_be_deleted(self, project: Path) -> None:
        script = _script(project, "s.sh")

        await _handler(project).delete_script({"name": "s.sh", "confirm": True})

        assert not script.exists()

    async def test_a_folder_named_like_a_script_is_not_deleted(
        self, project: Path
    ) -> None:
        (project / ".llm-orc" / "scripts" / "d.py").mkdir()

        with pytest.raises(NotFoundInScopeError):
            await _handler(project).delete_script({"name": "d.py", "confirm": True})

    async def test_the_global_scope_is_left_to_itself(self, project: Path) -> None:
        other = _write(resolve_global_config_dir() / "scripts" / "s.py")

        with pytest.raises(ValueError, match="global tier"):
            await _handler(project).delete_script({"name": "s.py", "confirm": True})

        assert other.exists()


_PRIMITIVE = "primitives/file_ops/read_file.py"

# One name four ways: as written, with a leading scripts/, with a hyphen, both.
_SPELLINGS = (
    "cat/hy_phen.py",
    "scripts/cat/hy_phen.py",
    "cat/hy-phen.py",
    "scripts/cat/hy-phen.py",
)


def _global(name: str) -> Path:
    return _write(resolve_global_config_dir() / "scripts" / name)


def _library(project: Path, name: str) -> Path:
    return _write(project / "llm-orchestra-library" / "scripts" / name)


async def _delete(project: Path, name: str, **arguments: Any) -> dict[str, Any]:
    return await _handler(project).delete_script(
        {"name": name, "confirm": True, **arguments}
    )


async def _create(project: Path, name: str, **arguments: Any) -> dict[str, Any]:
    return await _handler(project).create_script({"name": name, **arguments})


def _files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def _elsewhere(name: str, scope: str, tier: str, path: Path | str) -> str:
    return (
        f"Script '{name}' is not in scope '{scope}'; "
        f"it lives in the {tier} tier at {path}"
    )


class TestDeletingByTheNamesARunTakes:
    @pytest.mark.parametrize("scope", ["project", "global"])
    @pytest.mark.parametrize(
        ("name", "file"),
        [
            ("cat/who.py", "cat/who.py"),
            ("scripts/cat/who.py", "cat/who.py"),
            ("cat/hy-phen.py", "cat/hy_phen.py"),
            ("scripts/cat/who.py", "scripts/cat/who.py"),
        ],
    )
    async def test_the_file_the_name_finds_in_the_scope_goes(
        self, project: Path, scope: str, name: str, file: str
    ) -> None:
        path = _script(project, file) if scope == "project" else _global(file)

        answer = await _delete(project, name, scope=scope)

        assert answer == {"deleted": True, "name": name, "path": str(path)}
        assert not path.exists()

    async def test_only_the_first_spelling_goes(self, project: Path) -> None:
        written = _script(project, "cat/hy-phen.py")
        other = _script(project, "cat/hy_phen.py")

        await _delete(project, "cat/hy-phen.py")

        assert (written.exists(), other.exists()) == (False, True)

    @pytest.mark.parametrize("scope", ["project", "global"])
    async def test_a_name_in_two_tiers_goes_from_the_one_asked_for(
        self, project: Path, scope: str
    ) -> None:
        files = {
            "project": _script(project, "cat/who.py"),
            "global": _global("cat/who.py"),
        }

        await _delete(project, "cat/who.py", scope=scope)

        assert {tier: path.exists() for tier, path in files.items()} == {
            tier: tier != scope for tier in files
        }

    @pytest.mark.parametrize("name", ["cat/hy-phen.py", "scripts/cat/hy_phen.py"])
    @pytest.mark.parametrize(
        ("tier", "scope"),
        [
            ("project", "global"),
            ("global", "project"),
            ("library", "project"),
            ("library", "global"),
        ],
    )
    async def test_a_name_in_another_tier_says_which_and_where(
        self, project: Path, name: str, tier: str, scope: str
    ) -> None:
        make = {
            "project": lambda: _script(project, "cat/hy_phen.py"),
            "global": lambda: _global("cat/hy_phen.py"),
            "library": lambda: _library(project, "cat/hy_phen.py"),
        }
        path = make[tier]()

        with pytest.raises(ValueError, match="is not in scope") as refused:
            await _delete(project, name, scope=scope)

        assert str(refused.value) == _elsewhere(name, scope, tier, path)
        assert not isinstance(refused.value, NotFoundInScopeError)
        assert path.exists()

    @pytest.mark.parametrize("scope", ["project", "global"])
    async def test_a_packaged_name_says_so(self, project: Path, scope: str) -> None:
        path = Path((await _handler(project).get_script({"name": _PRIMITIVE}))["path"])

        with pytest.raises(ValueError, match="is not in scope") as refused:
            await _delete(project, _PRIMITIVE, scope=scope)

        assert str(refused.value) == _elsewhere(_PRIMITIVE, scope, "packaged", path)
        assert path.exists()

    async def test_a_file_outside_the_scripts_folders_is_not_called_missing(
        self, project: Path
    ) -> None:
        path = _write(project / "tools" / "x.py")

        with pytest.raises(ValueError, match="is not in scope") as refused:
            await _delete(project, "tools/x.py")

        assert str(refused.value) == (
            "Script 'tools/x.py' is not in scope 'project'; "
            f"a run finds it outside the scripts folders at {path}"
        )
        assert path.exists()

    @pytest.mark.parametrize("file", _SPELLINGS)
    @pytest.mark.parametrize("name", _SPELLINGS)
    @pytest.mark.parametrize("scope", ["project", "global"])
    async def test_what_a_run_finds_for_the_name_is_what_goes(
        self, project: Path, scope: str, name: str, file: str
    ) -> None:
        path = _script(project, file) if scope == "project" else _global(file)
        try:
            found, _ = ScriptResolver(project_dir=project).resolve_and_classify(name)
        except ScriptNotFoundError:
            with pytest.raises(NotFoundInScopeError):
                await _delete(project, name, scope=scope)
            assert path.exists()
            return

        answer = await _delete(project, name, scope=scope)

        assert (found, answer["path"]) == (str(path), str(path))
        assert not path.exists()

    async def test_a_run_that_finds_the_projects_file_leaves_the_global_one(
        self, project: Path
    ) -> None:
        name = "scripts/cat/hy-phen.py"
        mine = _script(project, "cat/hy_phen.py")
        other = _global("cat/hy_phen.py")

        with pytest.raises(ValueError, match="is not in scope") as refused:
            await _delete(project, name, scope="global")

        assert str(refused.value) == _elsewhere(name, "global", "project", mine)
        await _delete(project, name)
        assert (mine.exists(), other.exists()) == (False, True)

    async def test_a_linked_folder_does_not_stand_for_the_scopes_own(
        self, project: Path
    ) -> None:
        linked_to = _global("cat/who.py")
        own = _global("shared/who.py")
        (project / ".llm-orc" / "scripts" / "shared").symlink_to(linked_to.parent)

        answer = await _delete(project, "shared/who.py", scope="global")

        assert answer["path"] == str(own)
        assert (own.exists(), linked_to.exists()) == (False, True)

    async def test_with_none_of_its_own_the_linked_file_a_run_finds_goes(
        self, project: Path
    ) -> None:
        linked_to = _global("cat/who.py")
        link = project / ".llm-orc" / "scripts" / "shared"
        link.symlink_to(linked_to.parent)

        answer = await _delete(project, "shared/who.py", scope="global")

        assert answer["path"] == str(link / "who.py")
        assert not linked_to.exists()

    async def test_a_folder_of_that_name_ahead_does_not_hide_the_scopes_file(
        self, project: Path
    ) -> None:
        (project / ".llm-orc" / "scripts" / "d.py").mkdir()
        own = _global("d.py")

        answer = await _delete(project, "d.py", scope="global")

        assert answer["path"] == str(own)
        assert not own.exists()

    async def test_a_respelled_name_through_a_linked_folder_is_refused(
        self, project: Path
    ) -> None:
        outside = _write(project / "elsewhere" / "hy_phen.py")
        (project / ".llm-orc" / "scripts" / "cat").symlink_to(outside.parent)

        with pytest.raises(ValueError, match="outside"):
            await _delete(project, "scripts/cat/hy-phen.py")

        assert outside.exists()

    @pytest.mark.parametrize("name", ["cat/hy-phen.py", "scripts/cat/hy-phen.py"])
    async def test_a_linked_script_loses_the_link_and_keeps_its_target(
        self, project: Path, name: str
    ) -> None:
        target = _write(project / "elsewhere.py")
        link = project / ".llm-orc" / "scripts" / "cat" / "hy_phen.py"
        link.parent.mkdir(parents=True)
        link.symlink_to(target)

        answer = await _delete(project, name)

        assert answer["path"] == str(link)
        assert (link.is_symlink(), target.exists()) == (False, True)

    async def test_without_confirm_nothing_goes(self, project: Path) -> None:
        path = _script(project, "cat/who.py")

        with pytest.raises(ValueError, match="Confirmation"):
            await _handler(project).delete_script({"name": "scripts/cat/who.py"})

        assert path.exists()

    async def test_a_name_that_leaves_the_folder_once_respelled_is_refused(
        self, project: Path
    ) -> None:
        outside = _write(project / "outside.py")

        with pytest.raises(ValueError, match="outside"):
            await _delete(project, f"scripts/{outside}")

        assert outside.exists()


class TestCreatingByTheNamesARunTakes:
    @pytest.mark.parametrize("scope", ["project", "global"])
    @pytest.mark.parametrize(
        ("name", "file"),
        [
            ("cat/new.py", "cat/new.py"),
            ("scripts/cat/new.py", "cat/new.py"),
            ("scripts/new.py", "new.py"),
            ("cat/hy-phen.py", "cat/hy-phen.py"),
        ],
    )
    async def test_the_file_is_made_where_a_run_finds_the_name(
        self, project: Path, scope: str, name: str, file: str
    ) -> None:
        folders = {
            "project": project / ".llm-orc" / "scripts",
            "global": resolve_global_config_dir() / "scripts",
        }

        made = await _create(project, name, scope=scope)

        assert made["path"] == str(folders[scope] / file)
        opened = await _handler(project).get_script({"name": name})
        assert opened["path"] == made["path"]

    @pytest.mark.parametrize(
        ("existing", "name"),
        [
            ("cat/who.py", "cat/who.py"),
            ("cat/who.py", "scripts/cat/who.py"),
            ("scripts/cat/who.py", "scripts/cat/who.py"),
            ("cat/hy_phen.py", "cat/hy-phen.py"),
            ("cat/hy_phen.py", "scripts/cat/hy-phen.py"),
        ],
    )
    async def test_a_name_that_already_finds_a_file_is_refused_with_the_file(
        self, project: Path, existing: str, name: str
    ) -> None:
        path = _script(project, existing, "# mine\n")
        scripts = project / ".llm-orc" / "scripts"

        with pytest.raises(ValueError, match="already exists") as refused:
            await _create(project, name)

        assert str(refused.value) == f"Script '{name}' already exists: {path}"
        assert _files(scripts) == {existing}
        assert path.read_text() == "# mine\n"

    @pytest.mark.parametrize("tier", ["global", "library", "packaged"])
    async def test_a_name_only_another_tier_has_is_made(
        self, project: Path, tier: str
    ) -> None:
        name = _PRIMITIVE if tier == "packaged" else "cat/who.py"
        if tier == "global":
            _global(name)
        if tier == "library":
            _library(project, name)

        made = await _create(project, name)

        assert made["path"] == str(project / ".llm-orc" / "scripts" / name)

    @pytest.mark.parametrize("name", ["cat/new.py", "scripts/cat/new.py"])
    async def test_with_no_project_nothing_is_made(
        self, project: Path, name: str
    ) -> None:
        shutil.rmtree(project / ".llm-orc")

        with pytest.raises(ValueError, match="No project directory"):
            await _create(project, name)

        assert _files(project) == set()

    async def test_a_name_that_leaves_the_folder_once_respelled_is_refused(
        self, project: Path
    ) -> None:
        outside = project / "outside.py"

        with pytest.raises(ValueError, match="outside"):
            await _create(project, f"scripts/{outside}")

        assert not outside.exists()


_WHO = "cat/who.py"


def _who(project: Path) -> Path:
    return project / ".llm-orc" / "scripts" / _WHO


@pytest.fixture
def below(project: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder under the project, with no ``.llm-orc`` yet, to start from."""
    folder = project / "sub"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def _found_handler() -> ScriptHandler:
    """One that is given no project, as a server is."""
    return ScriptHandler(config_manager=ConfigurationManager(provision=False))


async def _deletes_what_get_shows(handler: ScriptHandler, *files: Path) -> None:
    there = {path for path in files if path.exists()}
    try:
        shown: Path | None = Path((await handler.get_script({"name": _WHO}))["path"])
    except NotFoundInScopeError:
        shown = None

    deleting = handler.delete_script({"name": _WHO, "confirm": True})
    if shown is None:
        with pytest.raises(NotFoundInScopeError):
            await deleting
    else:
        assert (await deleting)["path"] == str(shown)

    assert {path for path in files if path.exists()} == there - {shown}


class TestTheProjectAWriteUses:
    """Create and delete use the project that get reads, at each call."""

    @pytest.mark.parametrize(
        ("in_old", "in_new"), [(True, False), (False, True), (True, True)]
    )
    async def test_delete_after_a_nearer_project_is_made(
        self, project: Path, below: Path, in_old: bool, in_new: bool
    ) -> None:
        handler = _found_handler()
        (below / ".llm-orc").mkdir()
        for folder, wanted in ((project, in_old), (below, in_new)):
            if wanted:
                _write(_who(folder))

        await _deletes_what_get_shows(handler, _who(project), _who(below))

    @pytest.mark.parametrize("in_old", [True, False])
    async def test_delete_after_the_nearer_project_is_removed(
        self, project: Path, below: Path, in_old: bool
    ) -> None:
        _write(_who(below))
        handler = _found_handler()
        shutil.rmtree(below / ".llm-orc")
        if in_old:
            _write(_who(project))

        await _deletes_what_get_shows(handler, _who(project))

    @pytest.mark.parametrize("change", ["made", "removed"])
    async def test_create_writes_where_get_finds_it(
        self, project: Path, below: Path, change: str
    ) -> None:
        if change == "removed":
            (below / ".llm-orc").mkdir()
        handler = _found_handler()
        if change == "made":
            (below / ".llm-orc").mkdir()
        else:
            (below / ".llm-orc").rmdir()

        made = await handler.create_script({"name": _WHO})

        assert made["path"] == str(_who(below if change == "made" else project))
        opened = await handler.get_script({"name": _WHO})
        assert opened["path"] == made["path"]

    async def test_a_project_made_where_there_was_none_is_written_to(
        self, project: Path
    ) -> None:
        shutil.rmtree(project / ".llm-orc")
        handler = _handler(project)
        path = _write(_who(project))

        await _deletes_what_get_shows(handler, path)

    async def test_a_project_that_was_set_stays_the_project(
        self, project: Path, tmp_path: Path
    ) -> None:
        given = tmp_path / "given"
        (given / ".llm-orc").mkdir(parents=True)
        mine = _write(_who(project))
        handler = _found_handler()
        handler.set_project_context(ProjectContext.create(given))

        made = await handler.create_script({"name": _WHO})

        assert made["path"] == str(_who(given.resolve()))
        await _deletes_what_get_shows(handler, _who(given.resolve()), mine)
        assert mine.exists()


class TestTheDescription:
    """A Python script's description is its module docstring."""

    @pytest.mark.parametrize(
        ("source", "description"),
        [
            (
                '"""First line.\n\nSecond line.\nThird.\n"""\n',
                "First line.\n\nSecond line.\nThird.",
            ),
            ('#!/usr/bin/env python\n"""One line."""\n', "One line."),
            ('"""\nNext line.\n"""\n', "Next line."),
            ('\ufeff"""After a byte order mark."""\n', "After a byte order mark."),
            ('import sys\n\n\ndef f() -> None:\n    """Not the module\'s."""\n', ""),
            ('"""Cut off."""\ndef (:\n', ""),
            ('"""Never closed.\n', ""),
            ('"""Holds a null."""\n\0\n', ""),
        ],
        ids=[
            "from the opening line",
            "one line",
            "from the next line",
            "byte order mark",
            "none",
            "does not parse",
            "never closed",
            "null byte",
        ],
    )
    async def test_of_a_python_script(
        self, project: Path, source: str, description: str
    ) -> None:
        _script(project, "s.py", source)

        opened = await _handler(project).get_script({"name": "s.py"})

        assert opened["description"] == description

    @pytest.mark.parametrize(
        ("name", "source"),
        [
            ("s.sh", "#!/bin/sh\necho '''\necho two\necho '''\n"),
            ("s.js", '"use strict"\n'),
        ],
    )
    async def test_quotes_in_another_language_are_not_one(
        self, project: Path, name: str, source: str
    ) -> None:
        _script(project, name, source)

        opened = await _handler(project).get_script({"name": name})

        assert opened["description"] == ""
