"""The inputs the library commands and MCP library tools meet, one by one."""

import asyncio
import builtins
import io
import os
import stat
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.shell_completion import ShellComplete
from click.testing import CliRunner, Result
from mcp.server.fastmcp.exceptions import ToolError

from llm_orc.cli import cli
from llm_orc.core.config import library_source
from llm_orc.mcp.server import MCPServer


@pytest.fixture(autouse=True)
def beside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where a source checkout's own library would be: absent until a test
    makes it."""
    monkeypatch.delenv("LLM_ORC_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LLM_ORC_LIBRARY_SOURCE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        library_source, "_PACKAGE_DIR", tmp_path / "install" / "src" / "llm_orc"
    )
    return tmp_path / "install" / "llm-orchestra-library"


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "lib"
    (root / "ensembles").mkdir(parents=True)
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(root))
    return root


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    (root / ".llm-orc").mkdir(parents=True)
    monkeypatch.chdir(root)
    return root


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _ensemble(library: Path, at: str, name: str | None = None) -> Path:
    head = f"name: {name}\n" if name else ""
    return _write(
        library / "ensembles" / f"{at}.yaml",
        f"{head}description: about {at}\nagents:\n  - name: a\n    model_profile: p\n",
    )


def _files(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    )


def _run(*args: str, answer: str | None = None) -> Result:
    return CliRunner().invoke(cli, ["library", *args], input=answer)


def _said(*args: str) -> str:
    result = _run(*args)
    assert result.exit_code == 0, result.output
    return result.output


def _refused(*args: str) -> str:
    result = _run(*args)
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    return result.output


def _tool(name: str, **arguments: Any) -> dict[str, Any]:
    _, result = asyncio.run(MCPServer()._mcp.call_tool(name, arguments))
    assert isinstance(result, dict)
    return result


def _sources(**arguments: Any) -> list[str]:
    rows = _tool("library_browse", browse_type="ensembles", **arguments)["ensembles"]
    return [row["source"] for row in rows]


# --- finding -------------------------------------------------------------


@pytest.mark.parametrize("state", ["populated", "empty", "ensembles-a-file"])
def test_the_projects_root_counts_when_its_library_holds_ensembles(
    project: Path, beside: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    checkout = project / "llm-orchestra-library"
    checkout.mkdir()
    if state == "populated":
        _ensemble(checkout, "c/one")
    elif state == "ensembles-a-file":
        _write(checkout / "ensembles", "")
    _ensemble(beside, "c/two")
    (project / "deep" / "er").mkdir(parents=True)
    monkeypatch.chdir(project / "deep" / "er")

    found = _tool("library_info")

    expected = checkout if state == "populated" else beside
    assert Path(found["path"]).resolve() == expected.resolve()


def test_with_no_project_the_current_directorys_library_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensemble(tmp_path / "llm-orchestra-library", "c/one")
    monkeypatch.chdir(tmp_path)

    assert "one" in _said("browse", "c")


def test_the_message_says_where_it_looked_and_that_remote_is_ignored(
    project: Path, beside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project / "llm-orchestra-library").mkdir()
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(project / "nowhere"))
    monkeypatch.setenv("LLM_ORC_LIBRARY_SOURCE", "remote")

    said = _refused("categories")

    assert f"LLM_ORC_LIBRARY_PATH={project / 'nowhere'}: not a directory" in said
    assert f"{project / 'llm-orchestra-library'}: no ensembles/ directory" in said
    assert f"{beside}: no such folder" in said
    assert "LLM_ORC_LIBRARY_SOURCE=remote is ignored" in said


def test_an_empty_folder_it_found_itself_is_not_the_library_for_info(
    project: Path,
) -> None:
    (project / "llm-orchestra-library" / "ensembles").mkdir(parents=True)

    info = _tool("library_info")

    assert info["exists"] is False
    assert info["path"]


@pytest.mark.parametrize("has_ensembles_folder", [True, False])
def test_an_empty_library_is_said_to_be_empty(
    library: Path, has_ensembles_folder: bool
) -> None:
    if not has_ensembles_folder:
        (library / "ensembles").rmdir()

    for command in (["categories"], ["browse"], ["browse", "c"]):
        assert "is empty" in _said(*command), command


# --- listing -------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [b"- a\n- b\n", b"a: [unclosed\n", b"name: \xff\xfe\n", b""],
    ids=["not-a-mapping", "not-yaml", "not-utf8", "empty"],
)
def test_a_file_that_cannot_be_read_as_an_ensemble_is_listed_by_file_name(
    library: Path, project: Path, content: bytes
) -> None:
    (library / "ensembles" / "c").mkdir()
    (library / "ensembles" / "c" / "odd.yaml").write_bytes(content)

    rows = _tool("library_browse", browse_type="ensembles")["ensembles"]

    assert [(row["name"], row["description"]) for row in rows] == [
        ("odd", "No description available")
    ]
    assert "odd\n    No description available" in _said("browse", "c")
    assert "c/odd" in _refused("show", "c/odd")
    _refused("copy", "c/odd")
    assert _files(project) == []


@pytest.mark.parametrize("text", ["agents: []\n", "description:\nagents: []\n"])
def test_a_missing_or_null_name_and_description_have_defaults(
    library: Path, text: str
) -> None:
    _write(library / "ensembles" / "c" / "bare.yaml", text)

    (row,) = _tool("library_browse", browse_type="ensembles")["ensembles"]

    assert (row["name"], row["description"]) == ("bare", "No description available")
    assert _tool("library_search", query="available")["total"] == 0


def test_the_category_filter(library: Path) -> None:
    for at in ("loose", "b/two", "a/one", "a/deep/three"):
        _ensemble(library, at)
    _write(library / "scripts" / "only-scripts" / "s.py", "")

    def under(*names: str) -> list[str]:
        return [f"ensembles/{name}.yaml" for name in names]

    assert _sources() == under("a/deep/three", "a/one", "b/two", "loose")
    assert _sources(category="a") == under("a/deep/three", "a/one")
    assert _sources(category="a/deep") == under("a/deep/three")
    assert _sources(category="a/deep/") == under("a/deep/three")
    for nothing in ("z", "a/o", "../lib/ensembles/a"):
        assert _sources(category=nothing) == [], nothing
    scripts = _tool("library_browse", category="only-scripts")
    assert scripts["ensembles"] == []
    assert scripts["scripts"] == [
        {
            "name": "s",
            "category": "only-scripts",
            "path": str(library / "scripts" / "only-scripts" / "s.py"),
        }
    ]


def test_browse_says_how_many_sit_directly_under_ensembles(library: Path) -> None:
    _ensemble(library, "c/one")
    assert "directly under" not in _said("browse")

    _ensemble(library, "loose")
    _ensemble(library, "looser")

    assert "2 more directly under ensembles/" in _said("browse")


def test_the_known_categories_are_described_and_the_others_are_not(
    library: Path,
) -> None:
    known = {
        "code-analysis": "Code review and security analysis",
        "idea-exploration": "Concept mapping and perspective taking",
        "research-analysis": "Literature review and synthesis",
        "decision-support": "Strategic decisions and risk assessment",
        "problem-decomposition": "System breakdown and root cause analysis",
        "learning-facilitation": "Educational exploration and knowledge building",
    }
    for category in (*known, "examples"):
        _ensemble(library, f"{category}/one")

    lines = _said("categories").splitlines()

    for category, description in known.items():
        assert f"  {category:<20} {description}" in lines
    assert "  examples" in lines


def test_a_tab_press_offers_categories_before_the_slash_and_else_nothing(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("code/one", "craft/two", "loose"):
        _ensemble(library, name)

    def offered(incomplete: str) -> list[str]:
        completion = ShellComplete(cli, {}, "llm-orc", "_LLM_ORC_COMPLETE")
        items = completion.get_completions(["library", "show"], incomplete)
        return [item.value for item in items]

    assert offered("") == ["code/", "craft/"]
    assert offered("cr") == ["craft/"]
    assert offered("nope/") == []
    monkeypatch.delenv("LLM_ORC_LIBRARY_PATH")
    assert offered("") == []


# --- showing -------------------------------------------------------------


@pytest.mark.parametrize(
    "depends_on",
    ["first", "[first]", "[{agent_name: first}]"],
    ids=["string", "names", "mappings"],
)
@pytest.mark.parametrize("suffix", ["", ".yaml"])
def test_show_reads_every_form_of_depends_on(
    library: Path, depends_on: str, suffix: str
) -> None:
    _write(
        library / "ensembles" / "c" / "one.yaml",
        "name: one\nagents:\n  - name: first\n    script: s.py\n"
        f"  - name: second\n    model_profile: p\n    depends_on: {depends_on}\n",
    )

    said = _said("show", f"c/one{suffix}")

    assert "• first (default)" in said
    assert "↳ depends on: first\n" in said
    assert "2. Sequential: second" in said


@pytest.mark.parametrize(
    ("agents", "count"),
    [("", 0), ("agents:\n", 0), ("agents: []\n", 0), ("agents:\n  - name: a\n", 1)],
)
def test_show_prints_no_execution_flow_when_nothing_depends(
    library: Path, agents: str, count: int
) -> None:
    _write(library / "ensembles" / "c" / "one.yaml", f"name: one\n{agents}")

    said = _said("show", "c/one")

    assert f"Agents: {count}" in said
    assert "Execution Flow" not in said


def test_a_name_that_leads_out_by_a_link_or_a_path_is_refused(
    library: Path, project: Path, tmp_path: Path
) -> None:
    outside = _ensemble(tmp_path / "elsewhere", "secret")
    _ensemble(library, "c/one")
    (library / "ensembles" / "c" / "linked.yaml").symlink_to(outside)
    _write(library / "profiles" / "p.yaml", "name: p\n")
    (library / "ensembles" / "c" / "sideways.yaml").symlink_to(
        library / "profiles" / "p.yaml"
    )

    for name in ("c/linked", "c/sideways", "../profiles/p"):
        assert "not allowed" in _refused("show", name)
        assert "not allowed" in _refused("copy", name)
    with pytest.raises(ToolError, match="not allowed"):
        _tool("library_copy", source=str(outside))
    assert _files(project) == []


def test_an_absolute_path_into_the_library_is_still_an_ensemble(
    library: Path, project: Path
) -> None:
    source = _ensemble(library, "c/file-name", "given-name")

    _tool("library_copy", source=str(source))

    assert _files(project / ".llm-orc") == ["ensembles/given-name.yaml"]


@pytest.mark.parametrize(
    ("at", "content"),
    [
        ("c/data.json", '{"name": "renamed", "inputs": []}\n'),
        ("c/README.md", "# c\n\n- not a mapping\n"),
    ],
    ids=["data", "readme"],
)
def test_a_file_under_ensembles_that_is_not_yaml_is_not_an_ensemble(
    library: Path, project: Path, at: str, content: str
) -> None:
    _write(library / "ensembles" / at, content)

    for command in ("show", "copy"):
        assert f"not found in library: ensembles/{at}" in _refused(command, at)
    assert _files(project) == []
    _tool("library_copy", source=f"ensembles/{at}")

    name = Path(at).name
    assert _files(project / ".llm-orc") == [f"ensembles/{name}"]
    assert (project / ".llm-orc" / "ensembles" / name).read_text() == content


def test_the_terminal_takes_the_yaml_file_beside_one_of_the_bare_name(
    library: Path, project: Path
) -> None:
    _ensemble(library, "c/one", "one")
    _write(library / "ensembles" / "c" / "one", "notes\n")

    assert "Ensemble: one\n" in _said("show", "c/one")
    _said("copy", "c/one")

    assert _files(project / ".llm-orc") == ["ensembles/one.yaml"]


# --- copying -------------------------------------------------------------


@pytest.mark.parametrize("place", ["project", "bare", "global"])
@pytest.mark.parametrize(
    "answer", [None, "y\n", "n\n", ""], ids=["new", "yes", "no", "end-of-input"]
)
def test_copy_into_each_place(
    library: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    answer: str | None,
) -> None:
    source = _ensemble(library, "c/one", "one")
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    if place == "project":
        (folder / ".llm-orc").mkdir()
    target = (
        Path(os.environ["XDG_CONFIG_HOME"]) / "llm-orc"
        if place == "global"
        else folder / ".llm-orc"
    )
    copy = target / "ensembles" / "one.yaml"
    if answer is not None:
        _write(copy, "name: mine\n")
    flags = ["--global"] if place == "global" else []

    result = _run("copy", "c/one", *flags, answer=answer)

    overwritten = answer in (None, "y\n")
    asked = "Ensemble 'one' already exists. Overwrite?" in result.output
    assert asked is (answer is not None), result.output
    assert ("Copy cancelled." in result.output) is (answer == "n\n"), result.output
    assert result.exit_code == (1 if answer == "" else 0), result.output
    assert copy.read_text() == (source.read_text() if overwritten else "name: mine\n")
    assert _files(target) == ["ensembles/one.yaml"]
    if overwritten:
        kind = "global" if place == "global" else "local"
        assert f"Copied one to {kind} config ({copy})" in result.output


def test_with_a_home_llm_orc_a_folder_under_home_is_in_that_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".llm-orc").mkdir(parents=True)
    (home / "code").mkdir()
    _ensemble(home / "llm-orchestra-library", "c/one", "one")
    monkeypatch.chdir(home / "code")

    _said("copy", "c/one")

    assert _files(home / ".llm-orc") == ["ensembles/one.yaml"]
    assert not (home / "code" / ".llm-orc").exists()


@pytest.mark.parametrize(
    ("name", "written"),
    [(None, "file-name.yaml"), ("nest/inner", "nest/inner.yaml")],
    ids=["missing", "with-a-slash"],
)
def test_the_copy_is_named_after_the_ensemble(
    library: Path, project: Path, name: str | None, written: str
) -> None:
    _ensemble(library, "c/file-name", name)

    _said("copy", "c/file-name")

    assert _files(project / ".llm-orc" / "ensembles") == [written]


def test_a_destination_names_the_copy(library: Path, project: Path) -> None:
    _ensemble(library, "c/one", "one")

    _tool("library_copy", source="ensembles/c/one", destination="other.yaml")

    assert _files(project / ".llm-orc" / "ensembles") == ["other.yaml"]


@pytest.mark.parametrize("mode", [0o600, 0o755])
def test_a_copy_keeps_the_files_mode_new_and_overwritten(
    library: Path, project: Path, mode: int
) -> None:
    script = _write(library / "scripts" / "cat" / "s.py", "#!/usr/bin/env python\n")
    script.chmod(mode)
    copy = project / ".llm-orc" / "scripts" / "s.py"

    _tool("library_copy", source="scripts/cat/s.py")
    assert stat.S_IMODE(copy.stat().st_mode) == mode

    copy.chmod(0o644)
    _tool("library_copy", source="scripts/cat/s.py", overwrite=True)
    assert stat.S_IMODE(copy.stat().st_mode) == mode


def test_an_overwrite_that_fails_leaves_the_old_file_whole(
    library: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensemble(library, "c/one", "one")
    copy = _write(project / ".llm-orc" / "ensembles" / "one.yaml", "name: mine\n")

    def fail(*_args: object) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", fail)

    assert "disk gone" in _run("copy", "c/one", answer="y\n").output
    assert copy.read_text() == "name: mine\n"
    assert _files(project / ".llm-orc") == ["ensembles/one.yaml"]


def test_a_target_that_links_out_of_the_folder_is_not_written(
    library: Path, project: Path
) -> None:
    _ensemble(library, "c/one", "one")
    outside = project / "elsewhere.yaml"
    (project / ".llm-orc" / "ensembles").mkdir()
    (project / ".llm-orc" / "ensembles" / "one.yaml").symlink_to(outside)

    assert "not allowed" in _refused("copy", "c/one")
    assert not outside.exists()


def test_a_target_folder_that_cannot_be_written_is_reported(
    library: Path, project: Path
) -> None:
    _ensemble(library, "c/one", "one")
    folder = project / ".llm-orc" / "ensembles"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        assert "Error:" in _refused("copy", "c/one")
    finally:
        folder.chmod(0o700)


# --- the bounds ----------------------------------------------------------


@pytest.fixture
def opened(library: Path, monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """How often each of the library's ensembles and scripts is opened."""
    counts: Counter[str] = Counter()
    real: Callable[..., Any] = io.open

    def count(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, str | os.PathLike):
            path = Path(file)
            if path.is_relative_to(library / "ensembles") or path.is_relative_to(
                library / "scripts"
            ):
                counts[path.relative_to(library).as_posix()] += 1
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", count)
    monkeypatch.setattr(builtins, "open", count)
    return counts


@pytest.fixture
def many(library: Path, project: Path) -> list[str]:
    names = [f"{category}/e{n}" for category in ("a", "b", "c") for n in range(20)]
    for name in names:
        _ensemble(library, name)
    return [f"ensembles/{name}.yaml" for name in names]


def test_browsing_a_category_opens_only_its_files(
    many: list[str], opened: Counter[str]
) -> None:
    _said("browse", "b")

    assert opened == {name: 1 for name in many if name.startswith("ensembles/b/")}


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("library_browse", {}), ("library_search", {"query": "e1"})],
)
def test_listing_everything_opens_each_file_once(
    many: list[str], opened: Counter[str], tool: str, arguments: dict[str, Any]
) -> None:
    _tool(tool, **arguments)

    assert opened == dict.fromkeys(many, 1)


def test_categories_info_and_a_tab_press_open_nothing(
    many: list[str], opened: Counter[str]
) -> None:
    completion = ShellComplete(cli, {}, "llm-orc", "_LLM_ORC_COMPLETE")

    offered = completion.get_completions(["library", "show"], "b/e1")
    _said("categories")
    _said("browse")
    _tool("library_info")

    assert len(offered) == 11
    assert opened == {}


def test_show_and_copy_open_one_ensemble(many: list[str], opened: Counter[str]) -> None:
    for command in (["show", "a/e3"], ["copy", "a/e3"]):
        opened.clear()
        _said(*command)
        assert opened == {"ensembles/a/e3.yaml": 1}, command

    opened.clear()
    _run("copy", "a/e3", answer="y\n")

    assert opened == {"ensembles/a/e3.yaml": 2}


def test_setup_opens_no_library_ensemble(many: list[str], opened: Counter[str]) -> None:
    MCPServer()

    assert opened == {}


def test_show_prints_the_profiles_formats_and_order(library: Path) -> None:
    _write(
        library / "ensembles" / "c" / "one.yaml",
        "name: one\ndescription: about one\nagents:\n"
        "  - name: first\n    model_profile: zed\n    output_format: json\n"
        "  - name: second\n    depends_on: [first]\n"
        "  - name: third\n    depends_on: [first, second]\n",
    )

    said = _said("show", "c/one")

    assert "Ensemble: one\n" in said
    assert "Description: about one\n" in said
    assert "Model Profiles:\n  • default\n  • zed\n\n" in said
    assert "• first (zed)\n    ↳ output format: json\n" in said
    assert "↳ depends on: first, second\n" in said
    assert "1. Parallel: first\n  2. Sequential: second, third\n" in said


def test_copying_a_missing_ensemble_fails_and_writes_nothing(
    library: Path, project: Path
) -> None:
    assert "c/absent" in _refused("copy", "c/absent")
    assert _files(project) == []
