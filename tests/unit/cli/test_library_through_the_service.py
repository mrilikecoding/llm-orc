"""The library commands and the MCP library tools, run against a real library."""

import asyncio
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from click.shell_completion import ShellComplete
from click.testing import CliRunner, Result
from mcp.server.fastmcp.exceptions import ToolError

import llm_orc
from llm_orc.cli import cli
from llm_orc.mcp.server import MCPServer

_REVIEW = """\
name: lantern-review
description: A review in a category
agents:
  - name: reader
    model_profile: lantern-fixture
"""

# Refused by a run: an LLM agent takes no `conversation` key.
_DETECTIVE = """\
name: lantern-detective
description: A nested story a run refuses
agents:
  - name: opening-scene
    model_profile: lantern-fixture
    conversation:
      max_turns: 1
  - name: closing-scene
    model_profile: lantern-fixture
    depends_on:
      - agent_name: opening-scene
"""

_SIMPLE = """\
name: lantern-simple
description: A nested ensemble whose name is not its file name
agents:
  - name: teller
    model_profile: lantern-fixture
"""

_TRIM = """\
name: wick-trim
description: An ensemble in a category of its own
agents:
  - name: trimmer
    model_profile: lantern-fixture
"""

# What to type after `<category>/`, and the description shown with it, for
# each category of the fixture library.
_TYPED = {
    "code-analysis": {"lantern-review": "A review in a category"},
    "examples": {
        "lantern-detective/ensemble": "A nested story a run refuses",
        "lantern-simple/ensemble": "A nested ensemble whose name is not its file name",
    },
    "lantern-craft": {"wick-trim": "An ensemble in a category of its own"},
}

_SIMPLE_SOURCE = "ensembles/examples/lantern-simple/ensemble.yaml"


@pytest.fixture(autouse=True)
def _no_ambient_library(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_ORC_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LLM_ORC_LIBRARY_SOURCE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_library(root: Path) -> Path:
    ensembles = root / "ensembles"
    _write(ensembles / "code-analysis" / "lantern-review.yaml", _REVIEW)
    _write(ensembles / "code-analysis" / "README.md", "# Code analysis\n")
    _write(ensembles / "examples" / "lantern-detective" / "ensemble.yaml", _DETECTIVE)
    _write(ensembles / "examples" / "lantern-simple" / "ensemble.yaml", _SIMPLE)
    _write(ensembles / "lantern-craft" / "wick-trim.yaml", _TRIM)
    _write(
        root / "scripts" / "specialized" / "lantern-science" / "probe.py",
        "print('{}')\n",
    )
    _write(
        root / "profiles" / "lantern-fixture.yaml",
        "name: lantern-fixture\nmodel: none\nprovider: llama-server\n",
    )
    _write(
        root / "templates" / "global-config.yaml",
        "model_profiles:\n  from-the-checkout:\n    model: none\n"
        "    provider: llama-server\n",
    )
    return root


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A library named by ``LLM_ORC_LIBRARY_PATH``."""
    root = _make_library(tmp_path / "lib")
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(root))
    return root


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project, with the cwd in a subfolder of it."""
    root = tmp_path / "proj"
    (root / ".llm-orc").mkdir(parents=True)
    (root / "sub").mkdir()
    monkeypatch.chdir(root / "sub")
    return root


def _global_dir() -> Path:
    return Path(os.environ["XDG_CONFIG_HOME"]) / "llm-orc"


def _files(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    )


def _library(*args: str, answer: str | None = None) -> Result:
    return CliRunner().invoke(cli, ["library", *args], input=answer)


def _tool(
    name: str, server: MCPServer | None = None, **arguments: Any
) -> dict[str, Any]:
    """Call the registered MCP tool, as an agent does."""
    server = server or MCPServer()
    _, result = asyncio.run(server._mcp.call_tool(name, arguments))
    assert isinstance(result, dict)
    return result


def _tool_refusal(name: str, **arguments: Any) -> str:
    """The message of a tool call that is refused, and did not crash."""
    with pytest.raises(ToolError) as refused:
        _tool(name, **arguments)
    cause = refused.value.__cause__
    assert isinstance(cause, ValueError), repr(cause)
    return str(refused.value)


# --- the terminal and MCP agree ------------------------------------------


@pytest.mark.parametrize("category", sorted(_TYPED))
def test_the_terminal_and_mcp_list_the_same_ensembles_in_a_category(
    library: Path, category: str
) -> None:
    browsed = _tool("library_browse", browse_type="ensembles", category=category)
    rows = browsed["ensembles"]
    shown = _library("browse", category)

    assert sorted(str(row.get("source")) for row in rows) == [
        f"ensembles/{category}/{typed}.yaml" for typed in _TYPED[category]
    ]
    assert shown.exit_code == 0, shown.output
    for other, names in _TYPED.items():
        for typed, description in names.items():
            assert (typed in shown.output) is (other == category), typed
            assert (description in shown.output) is (other == category), typed


def test_mcp_category_filters_scripts_and_search_finds_a_refused_file(
    library: Path,
) -> None:
    found = _tool("library_search", query="lantern-detective")
    filtered = _tool("library_browse", browse_type="all", category="lantern-science")

    assert [row["name"] for row in found["results"]["ensembles"]] == [
        "lantern-detective"
    ]
    assert filtered["ensembles"] == []
    assert [row["name"] for row in filtered["scripts"]] == ["probe"]


def test_categories_are_the_ones_the_library_has(library: Path) -> None:
    listed = _library("categories")
    bare = _library("browse")
    unknown = _library("browse", "no-such-category")

    assert listed.exit_code == 0, listed.output
    assert bare.exit_code == 0, bare.output
    for category in _TYPED:
        assert category in listed.output
        assert category in bare.output
    assert "research-analysis" not in listed.output
    assert unknown.exit_code == 0, unknown.output
    assert "lantern-craft" in unknown.output


def test_a_nested_category_works_from_both_doors(library: Path) -> None:
    _write(library / "ensembles" / "lantern-craft" / "primitive" / "spark.yaml", _TRIM)

    browsed = _tool("library_browse", category="lantern-craft/primitive")
    shown = _library("browse", "lantern-craft/primitive")

    assert [row["source"] for row in browsed["ensembles"]] == [
        "ensembles/lantern-craft/primitive/spark.yaml"
    ]
    assert shown.exit_code == 0, shown.output
    assert "spark" in shown.output
    assert "wick-trim" not in shown.output


# --- names a person can type ---------------------------------------------


def test_a_name_browse_prints_can_be_typed_into_show_and_copy(
    library: Path, project: Path
) -> None:
    listed = _library("browse", "examples")
    assert "lantern-simple/ensemble" in listed.output

    categories = _library("categories")
    shown = _library("show", "examples/lantern-simple/ensemble")
    copied = _library("copy", "examples/lantern-simple/ensemble")

    assert categories.exit_code == 0, categories.output
    assert shown.exit_code == 0, shown.output
    assert "teller" in shown.output
    assert copied.exit_code == 0, copied.output
    assert _files(project / ".llm-orc" / "ensembles") == ["lantern-simple.yaml"]
    assert not _global_dir().exists()


def test_tab_completion_offers_the_names_browse_takes(library: Path) -> None:
    completion = ShellComplete(cli, {}, "llm-orc", "_LLM_ORC_COMPLETE")

    offered = completion.get_completions(["library", "show"], "examples/lantern")

    assert sorted(item.value for item in offered) == [
        f"examples/{typed}" for typed in _TYPED["examples"]
    ]
    assert not (_global_dir() / "config.yaml").exists()


def test_show_reads_an_ensemble_whose_depends_on_holds_mappings(
    library: Path,
) -> None:
    shown = _library("show", "examples/lantern-detective/ensemble")

    assert shown.exit_code == 0, shown.output
    assert "closing-scene" in shown.output
    assert "opening-scene" in shown.output


# --- where a copy goes ---------------------------------------------------


@pytest.mark.parametrize("door", ["terminal", "mcp"])
def test_copy_from_a_project_subfolder_lands_in_the_project(
    library: Path, project: Path, door: str
) -> None:
    copied = project / ".llm-orc" / "ensembles"

    if door == "terminal":
        result = _library("copy", "examples/lantern-simple/ensemble")
        assert result.exit_code == 0, result.output
        assert str(copied / "lantern-simple.yaml") in result.output
    else:
        _tool("library_copy", source=_SIMPLE_SOURCE)
        _tool("library_copy", source="scripts/specialized/lantern-science/probe.py")
        assert _files(project / ".llm-orc" / "scripts") == ["probe.py"]

    assert _files(copied) == ["lantern-simple.yaml"]
    assert (copied / "lantern-simple.yaml").read_text() == _SIMPLE
    assert not (project / "sub" / ".llm-orc").exists()


def test_a_project_made_by_copy_in_a_bare_folder_is_the_one_mcp_copies_into(
    library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.chdir(bare)

    result = _library("copy", "examples/lantern-simple/ensemble")

    assert result.exit_code == 0, result.output
    assert _files(bare / ".llm-orc") == ["ensembles/lantern-simple.yaml"]
    assert "lantern-simple.yaml" in _tool_refusal("library_copy", source=_SIMPLE_SOURCE)
    assert _files(bare / ".llm-orc") == ["ensembles/lantern-simple.yaml"]


def test_copy_global_writes_the_ensemble_and_nothing_else(library: Path) -> None:
    result = _library("copy", "examples/lantern-simple/ensemble", "--global")

    assert result.exit_code == 0, result.output
    assert _files(_global_dir()) == ["ensembles/lantern-simple.yaml"]


@pytest.mark.parametrize(("answer", "kept"), [("n\n", True), ("y\n", False)])
@pytest.mark.parametrize("flags", [[], ["--global"]], ids=["project", "global"])
def test_copy_asks_before_overwriting_the_project_file(
    library: Path, project: Path, flags: list[str], answer: str, kept: bool
) -> None:
    target = _global_dir() if flags else project / ".llm-orc"
    mine = _write(target / "ensembles" / "lantern-simple.yaml", "name: mine\n")

    result = _library("copy", "examples/lantern-simple/ensemble", *flags, answer=answer)

    assert result.exit_code == 0, result.output
    assert mine.read_text() == ("name: mine\n" if kept else _SIMPLE)
    assert _files(target) == ["ensembles/lantern-simple.yaml"]
    assert not (project / "sub" / ".llm-orc").exists()


# --- refusals ------------------------------------------------------------


@pytest.mark.parametrize("command", ["show", "copy"])
def test_a_name_that_leads_out_of_the_library_ensembles_is_refused(
    library: Path, project: Path, command: str
) -> None:
    result = _library(command, "../profiles/lantern-fixture")

    assert result.exit_code == 1, result.output
    assert _files(project) == []
    _tool_refusal("library_copy", source="ensembles/../profiles/lantern-fixture.yaml")
    assert _files(project) == []


def test_a_file_that_is_not_a_mapping_is_listed_but_not_shown_or_copied(
    library: Path, project: Path
) -> None:
    _write(library / "ensembles" / "scraps" / "loose-list.yaml", "- one\n- two\n")

    listed = _library("browse", "scraps")
    shown = _library("show", "scraps/loose-list")
    copied = _library("copy", "scraps/loose-list")

    assert listed.exit_code == 0, listed.output
    assert "loose-list" in listed.output
    for refused in (shown, copied):
        assert refused.exit_code == 1
        assert isinstance(refused.exception, SystemExit), repr(refused.exception)
    _tool_refusal("library_copy", source="ensembles/scraps/loose-list.yaml")
    assert _files(project) == []


def test_an_ensemble_named_out_of_the_target_folder_is_not_copied(
    library: Path, project: Path
) -> None:
    _write(
        library / "ensembles" / "scraps" / "stray.yaml",
        _TRIM.replace("name: wick-trim", "name: ../../escaped"),
    )

    copied = _library("copy", "scraps/stray")

    assert copied.exit_code == 1, copied.output
    assert isinstance(copied.exception, SystemExit), repr(copied.exception)
    _tool_refusal("library_copy", source="ensembles/scraps/stray.yaml")
    assert _files(project) == []


def test_a_missing_ensemble_is_reported_once(library: Path) -> None:
    result = _library("show", "nope/absent-ensemble")

    assert result.exit_code == 1
    assert result.output.count("absent-ensemble") == 1, result.output


# --- finding the library -------------------------------------------------


def test_every_door_finds_the_checkout_in_the_project_root(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = _make_library(project / "llm-orchestra-library")
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / "not-there"))

    categories = _library("categories")
    listed = _library("browse", "lantern-craft")
    shown = _library("show", "lantern-craft/wick-trim")
    copied = _library("copy", "lantern-craft/wick-trim")
    server = MCPServer()
    info = _tool("library_info", server)
    found = _tool("library_search", server, query="wick-trim")

    for result in (categories, listed, shown, copied):
        assert result.exit_code == 0, result.output
    assert "lantern-craft" in categories.output
    assert "wick-trim" in listed.output
    assert "trimmer" in shown.output
    assert _files(project / ".llm-orc") == ["ensembles/wick-trim.yaml"]
    assert Path(info["path"]).resolve() == checkout.resolve()
    assert info["exists"] is True
    assert [row["name"] for row in found["results"]["ensembles"]] == ["wick-trim"]

    # The same server, moved to another project, reads that project's library.
    other = tmp_path / "other"
    (other / ".llm-orc").mkdir(parents=True)
    theirs = other / "llm-orchestra-library"
    _write(
        theirs / "ensembles" / "elsewhere" / "far-lamp.yaml",
        _TRIM.replace("name: wick-trim", "name: far-lamp"),
    )
    _tool("set_project", server, path=str(other))
    moved = _tool("library_info", server)
    browsed = _tool("library_browse", server)["ensembles"]
    found = _tool("library_search", server, query="far-lamp")
    _tool("library_copy", server, source="ensembles/elsewhere/far-lamp.yaml")

    assert Path(moved["path"]).resolve() == theirs.resolve()
    assert [row["name"] for row in browsed] == ["far-lamp"]
    assert [row["name"] for row in found["results"]["ensembles"]] == ["far-lamp"]
    assert _files(other / ".llm-orc") == ["ensembles/far-lamp.yaml"]

    # A folder the caller names is the library, with no ensembles in it.
    named = tmp_path / "named"
    _write(named / "scripts" / "own" / "only.py", "print('{}')\n")
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(named))

    assert Path(_tool("library_info")["path"]).resolve() == named.resolve()
    assert _tool("library_browse", browse_type="ensembles") == {"ensembles": []}


@pytest.fixture
def network_calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Refuses every name lookup and connection, and records each one."""
    calls: list[object] = []

    def refuse(*args: object, **_kwargs: object) -> None:
        calls.append(args)
        raise OSError("the network is off in this test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    return calls


def test_the_remote_source_setting_asks_nothing_of_the_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    network_calls: list[object],
) -> None:
    root = tmp_path / "proj"
    (root / ".llm-orc").mkdir(parents=True)
    _make_library(root / "llm-orchestra-library")
    monkeypatch.chdir(root)
    monkeypatch.setenv("LLM_ORC_LIBRARY_SOURCE", "remote")

    results = [
        _library("categories"),
        _library("browse", "lantern-craft"),
        _library("show", "lantern-craft/wick-trim"),
        _library("copy", "lantern-craft/wick-trim"),
    ]
    MCPServer()

    assert network_calls == []
    for result in results:
        assert result.exit_code == 0, result.output
    assert "from-the-checkout" in (_global_dir() / "config.yaml").read_text()
    assert (_global_dir() / "profiles" / "lantern-fixture.yaml").is_file()


_NO_LIBRARY_MCP = """\
import asyncio
from mcp.server.fastmcp.exceptions import ToolError
from llm_orc.mcp.server import MCPServer

async def main():
    server = MCPServer()._mcp
    info = (await server.call_tool("library_info", {}))[1]
    print(info["exists"], bool(info["path"]))
    for name, arguments in (
        ("library_browse", {}),
        ("library_search", {"query": "a"}),
        ("library_copy", {"source": "ensembles/code-analysis/security-review"}),
    ):
        try:
            await server.call_tool(name, arguments)
            print(name, "answered")
        except ToolError as error:
            crashed = not isinstance(error.__cause__, ValueError)
            print(name, "crashed" if crashed else "refused")

asyncio.run(main())
"""


def test_with_no_library_every_door_says_so(tmp_path: Path) -> None:
    """A source checkout may hold a library beside llm-orc's own source (CI
    fills the submodule), so llm-orc runs here from a copy of its source that
    has nothing beside it, until the end. It runs below the project, where a
    checkout in the current directory does not count."""
    source = tmp_path / "install" / "src"
    shutil.copytree(
        Path(llm_orc.__file__).parent,
        source / "llm_orc",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    root = tmp_path / "proj"
    (root / ".llm-orc").mkdir(parents=True)
    (root / "llm-orchestra-library" / "ensembles").mkdir(parents=True)
    _make_library(root / "sub" / "llm-orchestra-library")
    before = _files(root)

    def run(script: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", script, *args],
            cwd=root / "sub",
            env={**os.environ, "PYTHONPATH": str(source), **env},
            capture_output=True,
            text=True,
            timeout=60,
        )

    terminal = "from llm_orc.cli import cli; cli()"
    where = run("import llm_orc; print(llm_orc.__file__)")
    assert Path(where.stdout.strip()).is_relative_to(source)
    elsewhere = str(_make_library(tmp_path / "lib"))
    control = run(
        terminal, "library", "browse", "code-analysis", LLM_ORC_LIBRARY_PATH=elsewhere
    )
    assert control.returncode == 0, control.stderr

    for command in (
        ["categories"],
        ["browse"],
        ["browse", "code-analysis"],
        ["show", "code-analysis/security-review"],
        ["copy", "code-analysis/security-review"],
    ):
        result = run(terminal, "library", *command)
        said = result.stdout + result.stderr
        assert result.returncode == 1, f"{command}: {said}"
        assert "LLM_ORC_LIBRARY_PATH" in said, f"{command}: {said}"
        assert "Traceback" not in said
    assert _files(root) == before

    tools = run(_NO_LIBRARY_MCP)
    assert tools.stdout.splitlines() == [
        "False True",
        "library_browse refused",
        "library_search refused",
        "library_copy refused",
    ], tools.stderr

    _make_library(source.parent / "llm-orchestra-library")
    beside = run(terminal, "library", "browse", "lantern-craft")

    assert beside.returncode == 0, beside.stderr
    assert "wick-trim" in beside.stdout


# --- nothing below the CLI imports it -----------------------------------


def test_the_cli_library_package_is_gone() -> None:
    package = Path(llm_orc.__file__).parent

    assert list((package / "cli_library").rglob("*.py")) == []


def test_the_service_and_mcp_import_nothing_from_the_cli() -> None:
    script = (
        "import sys\n"
        "import llm_orc.core.execution.executor_factory\n"
        "import llm_orc.services.orchestra_service\n"
        "import llm_orc.mcp.server\n"
        "print(sorted(m for m in sys.modules if m.startswith('llm_orc.cli')))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
