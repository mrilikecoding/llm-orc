"""Scripts, as a run, the terminal, REST and the agents' tools answer for them.

What a run does is read from a real script-only ensemble that names the script.
The other answers come from the CLI, the served app or its /mcp route. The
scripts used print the path they were started by, their stdin, the input
variables and their working folder.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
import yaml
from click.testing import CliRunner, Result
from fastapi.testclient import TestClient

import llm_orc
import llm_orc.web.api as web_api
from llm_orc.cli import cli
from llm_orc.core.config.config_manager import resolve_global_config_dir
from tests.unit.web.test_api_profile_operations import _client, _Mcp

pytestmark = pytest.mark.usefixtures("restored_signal_handlers")

_REPO = Path(__file__).resolve().parents[2]
_PRIMITIVES = Path(llm_orc.__file__).resolve().parent / "primitives"

_WHO = """import json, os, sys

print(json.dumps({
    "file": sys.argv[0],
    "cwd": os.getcwd(),
    "stdin": sys.stdin.read(),
    "INPUT_DATA": os.environ.get("INPUT_DATA"),
    "INPUT_TEXT": os.environ.get("INPUT_TEXT"),
    "AGENT_PARAMETERS": os.environ.get("AGENT_PARAMETERS"),
}))
"""

_WHO_SH = """b() { base64 | tr -d '\\n'; }
s=$(b)
d=$(printf %s "$INPUT_DATA" | b)
t=$(printf %s "$INPUT_TEXT" | b)
p=$(printf %s "$AGENT_PARAMETERS" | b)
printf '{"file": "%s", "cwd": "%s", "stdin": "%s", "INPUT_DATA": "%s", ' \\
  "$0" "$PWD" "$s" "$d"
printf '"INPUT_TEXT": "%s", "AGENT_PARAMETERS": "%s"}\\n' "$t" "$p"
"""

_BAD = """import sys

print("half of the answer")
sys.exit("broken on purpose")
"""

_SECRET = 'print("SECRET-OUTPUT")\n'

_PARAMETERS = {"k": "v é", "n": [1, 2]}
_TEXT = "hi there é\nsecond line"
_JSON = '{"a":1,    "b" : [2, "é"]}'
_LATER = json.dumps(
    {
        "agent_name": "earlier",
        "input_data": "line one\nline two",
        "context": {},
        "dependencies": {"x": {"response": "y"}},
    },
    indent=1,
)


@dataclass(frozen=True)
class _Project:
    root: Path

    @property
    def scripts(self) -> Path:
        return self.root / ".llm-orc" / "scripts"

    def write(self, relative: str, text: str = _WHO) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def script(self, name: str, text: str = _WHO) -> Path:
        return self.write(f".llm-orc/scripts/{name}", text)


def _global_script(name: str, text: str = _WHO) -> Path:
    target = resolve_global_config_dir() / "scripts" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Project:
    root = tmp_path / "project"
    (root / ".llm-orc" / "ensembles").mkdir(parents=True)
    (root / ".llm-orc" / "scripts").mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / "library"))
    monkeypatch.delenv("LLM_ORC_TEST_PRIMITIVES_DIR", raising=False)
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    return _Project(root)


def _cli(*arguments: str, piped: str | None = None) -> Result:
    return CliRunner().invoke(cli, list(arguments), input=piped)


def _ran(
    project: _Project,
    script: str,
    data: str | None = "hi",
    parameters: dict[str, Any] | None = None,
    piped: str | None = None,
) -> dict[str, Any]:
    """What one run of an ensemble whose first agent is ``script`` gave it."""
    ensembles = project.root / ".llm-orc" / "ensembles"
    name = f"e{len(list(ensembles.glob('*.yaml')))}"
    agent: dict[str, Any] = {"name": "first", "script": script}
    if parameters is not None:
        agent["parameters"] = parameters
    document = {"name": name, "description": "scripts", "agents": [agent]}
    (ensembles / f"{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    given = [] if data is None else [data]
    result = _cli("invoke", name, *given, "--output-format", "json", piped=piped)
    assert result.exit_code == 0, result.output
    answer = json.loads(result.stdout)["results"]["first"]
    assert answer["status"] == "success", answer
    assert '"stdin"' in answer["response"], f"{script}: {answer}"
    return dict(json.loads(answer["response"]))


def _printed(text: str) -> tuple[int, dict[str, Any]]:
    """Where a printing script's output starts in ``text``, and what it says."""
    decoder = json.JSONDecoder()
    for start in (match.start() for match in re.finditer(r"\{", text)):
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict) and "stdin" in value:
            return start, value
    raise AssertionError(f"no script output in: {text!r}")


def _assert_tests_as_run(result: Result, run: dict[str, Any]) -> None:
    """The terminal names the run's file first, then what the script got."""
    assert result.exit_code == 0, result.output
    start, got = _printed(result.stdout)
    assert run["file"] in result.stdout[:start], result.output
    assert got == run


def _url(name: str, suffix: str = "") -> str:
    return f"/api/scripts/{quote(name, safe='')}{suffix}"


def _rest_get(client: TestClient, name: str) -> dict[str, Any]:
    response = client.get(_url(name))
    assert response.status_code == 200, f"{name}: {response.text}"
    return dict(response.json())


def _rest_test(client: TestClient, name: str, **body: Any) -> dict[str, Any]:
    response = client.post(_url(name, "/test"), json=body)
    assert response.status_code == 200, f"{name}: {response.text}"
    return dict(response.json())


def _tool(mcp: _Mcp, tool: str, **arguments: Any) -> dict[str, Any]:
    result = mcp.call(tool, arguments)
    assert result.get("isError") is not True, f"{tool} {arguments}: {result}"
    return dict(result["structuredContent"])


def _refusal(mcp: _Mcp, tool: str, **arguments: Any) -> str:
    result = mcp.call(tool, arguments)
    assert result.get("isError") is True, f"{tool} {arguments}: {result}"
    return json.dumps(result["content"])


def _rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    names = [row["name"] for row in rows]
    assert len(names) == len(set(names)), sorted(names)
    return {row["name"]: row for row in rows}


# AC-1: the terminal


@pytest.mark.parametrize(
    ("data", "piped"),
    [
        (_TEXT, None),
        (_JSON, None),
        (_LATER, None),
        ("[1,  2]", None),
        (None, '{"x":  1}\n'),
    ],
    ids=["text", "json", "later", "list", "piped"],
)
def test_terminal_test_prints_the_runs_file_then_what_a_run_sends(
    project: _Project, data: str | None, piped: str | None
) -> None:
    project.script("cat/who.py")
    run = _ran(project, "cat/who.py", data, _PARAMETERS, piped)
    if data == _LATER:
        assert run["stdin"] == _LATER

    result = _cli(
        "scripts",
        "test",
        "cat/who.py",
        *([] if data is None else ["--input", data]),
        "--parameters",
        json.dumps(_PARAMETERS),
        piped=piped,
    )

    _assert_tests_as_run(result, run)


def test_terminal_test_runs_a_shell_script_with_no_exec_bit_as_a_run_does(
    project: _Project,
) -> None:
    script = project.script("cat/run.sh", _WHO_SH)
    assert not os.access(script, os.X_OK)
    run = _ran(project, "cat/run.sh", _TEXT, _PARAMETERS)
    assert base64.b64decode(run["INPUT_DATA"]).decode() == _TEXT
    script.chmod(0o644)

    result = _cli(
        "scripts",
        "test",
        "cat/run.sh",
        "--input",
        _TEXT,
        "--parameters",
        json.dumps(_PARAMETERS),
    )

    _assert_tests_as_run(result, run)


def test_terminal_test_of_a_failing_script_shows_what_it_wrote_and_exits_1(
    project: _Project,
) -> None:
    script = project.script("cat/bad.py", _BAD)

    result = _cli("scripts", "test", "cat/bad.py")

    assert result.exit_code == 1, result.output
    assert str(script) in result.stdout
    assert "half of the answer" in result.output
    assert "broken on purpose" in result.output
    assert result.output.index(str(script)) < result.output.index("half of")


def test_terminal_test_of_a_name_that_finds_nothing_names_it_and_runs_nothing(
    project: _Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = project.write("bin/llmorcword", "#!/bin/sh\ntouch ran-as-shell\n")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{command.parent}{os.pathsep}{os.environ['PATH']}")

    for name in ("cat/nope.py", "llmorcword"):
        result = _cli("scripts", "test", name)

        assert result.exit_code != 0, result.output
        assert name in result.output

    assert not (project.root / "ran-as-shell").exists()


def test_input_a_run_refuses_is_not_sent_through_any_door(project: _Project) -> None:
    ran = project.root / "ran"
    project.script("cat/mark.py", f"open({str(ran)!r}, 'w').close()\n")
    data = '{"agent_name": 1, "input_data": 2}'
    ensemble = {
        "name": "refused",
        "description": "scripts",
        "agents": [{"name": "first", "script": "cat/mark.py"}],
    }
    project.write(".llm-orc/ensembles/refused.yaml", yaml.safe_dump(ensemble))
    _cli("invoke", "refused", data)
    assert not ran.exists()

    shown = _cli("scripts", "test", "cat/mark.py", "--input", data)
    assert shown.exit_code != 0, shown.output
    assert isinstance(shown.exception, SystemExit), repr(shown.exception)
    with _client() as client:
        response = client.post(_url("cat/mark.py", "/test"), json={"input": data})
        assert response.status_code < 500, response.text
        if response.status_code == 200:
            assert response.json()["success"] is False, response.text
        answer = _Mcp(client).call(
            "test_script", {"name": "cat/mark.py", "input": data}
        )
        if answer.get("isError") is not True:
            assert answer["structuredContent"]["success"] is False, answer
    assert not ran.exists()


def test_a_script_ends_where_a_run_ends_it_and_every_door_says_so(
    project: _Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps = 'import time\n\ntime.sleep({})\nprint("finished")\n'
    project.script("cat/slowish.py", sleeps.format(1.5))
    path = str(project.script("cat/slow.py", sleeps.format(5)))
    # Inside the usual limit, so no door cuts it short.
    assert _cli("scripts", "test", "cat/slowish.py").exit_code == 0
    with _client() as client:
        assert _rest_test(client, "cat/slowish.py", input="hi")["success"] is True

    limit = {"performance": {"execution": {"default_timeout": 1}}}
    project.write(".llm-orc/config.yaml", yaml.safe_dump(limit))
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    ensemble = {
        "name": "slow",
        "description": "scripts",
        "agents": [{"name": "first", "script": "cat/slow.py"}],
    }
    project.write(".llm-orc/ensembles/slow.yaml", yaml.safe_dump(ensemble))
    run = _cli("invoke", "slow", "hi", "--output-format", "json")
    assert "timed out" in run.output, run.output
    assert "finished" not in run.output

    says_so = re.compile("time|too long", re.I)
    shown = _cli("scripts", "test", "cat/slow.py")
    assert shown.exit_code == 1, shown.output
    assert path in shown.stdout
    assert says_so.search(shown.output.replace(path, "")), shown.output
    with _client() as client:
        for answer in (
            _rest_test(client, "cat/slow.py", input="hi"),
            _tool(_Mcp(client), "test_script", name="cat/slow.py", input="hi"),
        ):
            assert answer["success"] is False, answer
            assert answer["path"] == path, answer
            assert says_so.search(answer["error"]), answer


# AC-2: the same file and input through every door


@pytest.mark.parametrize(
    ("name", "file"),
    [
        ("cat/who.py", "cat/who.py"),
        ("scripts/cat/who.py", "cat/who.py"),
        ("a/b/deep.py", "a/b/deep.py"),
        ("cat/hy-phen.py", "cat/hy_phen.py"),
        ("cat/run.sh", "cat/run.sh"),
    ],
)
def test_rest_and_tools_test_the_file_and_input_a_run_uses(
    project: _Project, name: str, file: str
) -> None:
    path = project.script(file, _WHO_SH if file.endswith(".sh") else _WHO)
    _global_script(file, _SECRET)
    cases = [(_TEXT, _PARAMETERS), (_JSON, None), (_LATER, _PARAMETERS)]
    runs = [_ran(project, name, data, parameters) for data, parameters in cases]
    assert runs[0]["file"] == str(path)

    with _client() as client:
        mcp = _Mcp(client)
        for (data, parameters), run in zip(cases, runs, strict=True):
            body: dict[str, Any] = {"input": data}
            if parameters is not None:
                body["parameters"] = parameters
            for answer in (
                _rest_test(client, name, **body),
                _tool(mcp, "test_script", name=name, **body),
            ):
                assert answer["success"] is True, answer
                assert answer["return_code"] == 0, answer
                assert answer["path"] == str(path), answer
                assert json.loads(answer["stdout"]) == run


def _assert_400(client: TestClient, mcp: _Mcp, names: list[str]) -> None:
    for name in names:
        for response in (
            client.get(_url(name)),
            client.post(_url(name, "/test"), json={"input": "hi"}),
        ):
            assert response.status_code == 400, f"{name}: {response.text}"
        _refusal(mcp, "get_script", name=name)
        _refusal(mcp, "test_script", name=name, input="hi")


def test_every_listed_name_opens_and_tests_in_all_three(project: _Project) -> None:
    project.write("rootonly.py")
    project.write(".llm-orc/own.py")
    library = project.write("llm-orchestra-library/scripts/lib/only.py")
    hidden = _global_script("cat/who.py", _SECRET)
    mine = {
        "top.py": ("", project.script("top.py"), "project"),
        "cat/who.py": ("cat", project.script("cat/who.py"), "project"),
        "a/b/deep.py": ("a/b", project.script("a/b/deep.py"), "project"),
        "cat/run.sh": ("cat", project.script("cat/run.sh", _WHO_SH), "project"),
        "primitives/mine/own.py": (
            "primitives/mine",
            project.script("primitives/mine/own.py"),
            "project",
        ),
        "cat/glob.py": ("cat", _global_script("cat/glob.py"), "global"),
        "lib/only.py": ("lib", library, "library"),
        "cat/x.bash": ("cat", project.script("cat/x.bash", _WHO_SH), "project"),
        "cat/x.js": ("cat", project.script("cat/x.js", ""), "project"),
        "cat/x.rb": ("cat", project.script("cat/x.rb", ""), "project"),
    }
    # Listed and opened, but not run: node and ruby may be absent.
    unrun = ("cat/x.js", "cat/x.rb")
    runs = {name: _ran(project, name, "hi") for name in mine if name not in unrun}
    _global_script("lib/only.py", _SECRET)
    # Global names a run finds in the project's own folder instead.
    project.write("hy_phen/x.py")
    shadowed = ["rootonly.py", "own.py", "hy-phen/x.py"]
    for name in shadowed:
        _global_script(name, _SECRET)
        assert _ran(project, name)["file"].startswith(str(project.root)), name

    with _client() as client:
        mcp = _Mcp(client)
        response = client.get("/api/scripts")
        assert response.status_code == 200, response.text
        rest = _rows(response.json()["scripts"])
        tool = _rows(_tool(mcp, "list_scripts")["scripts"])
        assert rest == tool

        for name, (category, path, scope) in mine.items():
            assert name in rest, sorted(rest)
            row = rest[name]
            assert (row["category"], row["path"], row["scope"]) == (
                category,
                str(path),
                scope,
            ), name
            if name in runs:
                assert runs[name]["file"] == str(path), name
        assert str(hidden) not in [row["path"] for row in rest.values()]

        packaged = {n for n, row in rest.items() if row["scope"] == "packaged"}
        assert "primitives/file_ops/read_file.py" in packaged, sorted(rest)
        assert set(rest) == set(mine) | packaged
        for name in packaged:
            assert Path(rest[name]["path"]) == _PRIMITIVES.parent / name, name

        _assert_400(client, mcp, shadowed)

        for name, row in rest.items():
            source = Path(row["path"]).read_text()
            for opened in (
                _rest_get(client, name),
                _tool(mcp, "get_script", name=name),
            ):
                assert (opened["name"], opened["path"], opened["source"]) == (
                    name,
                    row["path"],
                    source,
                )
            if name in unrun:
                continue
            answers = [
                _rest_test(client, name, input="hi"),
                _tool(mcp, "test_script", name=name, input="hi"),
            ]
            for answer in answers:
                assert answer["path"] == row["path"], name
                if name in runs:
                    assert answer["return_code"] == 0, answer
            assert answers[0]["return_code"] == answers[1]["return_code"], name
            shown = _cli("scripts", "test", name, "--input", "hi")
            assert row["path"] in shown.stdout, f"{name}: {shown.output}"
            assert shown.exit_code == (0 if answers[0]["return_code"] == 0 else 1)


def test_a_file_outside_the_scripts_folders_is_refused_not_swapped(
    project: _Project,
) -> None:
    outside = project.write("../outside.py", _SECRET).resolve()
    project.write("secret.py", _SECRET)
    project.write("notes/own.py", _SECRET)
    project.script("cat/who.py")
    # A same-named script a lookup could answer with instead.
    project.script("outside.py")
    refused = [
        str(outside),
        "../../secret.py",
        "cat/../../../secret.py",
        "notes/own.py",
        "secret.py",
    ]

    with _client() as client:
        mcp = _Mcp(client)
        for name in refused:
            for response in (
                client.get(_url(name)),
                client.post(_url(name, "/test"), json={"input": "hi"}),
            ):
                assert response.status_code == 400, f"{name}: {response.text}"
                assert "SECRET-OUTPUT" not in response.text, name
            for text in (
                _refusal(mcp, "get_script", name=name),
                _refusal(mcp, "test_script", name=name, input="hi"),
            ):
                assert "SECRET-OUTPUT" not in text, name

    for name in (str(outside), "notes/own.py"):
        result = _cli("scripts", "test", name)
        assert result.exit_code == 0, result.output
        assert "SECRET-OUTPUT" in result.output


# AC-3: from a subfolder


def _listed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, dict[str, Any]]]:
    """The rows over REST and the tools, from a service started here."""
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    with _client() as client:
        response = client.get("/api/scripts")
        assert response.status_code == 200, response.text
        tool = _tool(_Mcp(client), "list_scripts")
    return [_rows(response.json()["scripts"]), _rows(tool["scripts"])]


def test_every_door_finds_the_projects_file_from_two_folders_down(
    project: _Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    listable = {
        "cat/who.py": project.script("cat/who.py"),
        "scripts/cat/who.py": project.scripts / "cat" / "who.py",
        "a/b/deep.py": project.script("a/b/deep.py"),
    }
    # Files at the project's own top, one with no ending.
    at_top = {
        "bare.py": project.write("bare.py"),
        "bareword": project.write("bareword", _WHO_SH),
    }
    _global_script("cat/who.py", _SECRET)
    _global_script("a/b/deep.py", _SECRET)
    names = {**listable, **at_top}
    from_top = {name: _ran(project, name) for name in names}
    below = project.root / "sub" / "deeper"
    below.mkdir(parents=True)
    # Same names beside the caller, which no door may pick.
    project.write("sub/deeper/cat/who.py", _SECRET)
    project.write("sub/deeper/bare.py", _SECRET)
    monkeypatch.chdir(below)

    for name, path in names.items():
        run = _ran(project, name)
        assert run["file"] == str(path) == from_top[name]["file"], name
        assert run["cwd"] == str(below), name
        _assert_tests_as_run(_cli("scripts", "test", name, "--input", "hi"), run)

    with _client() as client:
        mcp = _Mcp(client)
        for name, path in listable.items():
            expected = {**from_top[name], "cwd": str(below)}
            assert _rest_get(client, name)["path"] == str(path), name
            assert _tool(mcp, "get_script", name=name)["path"] == str(path), name
            for answer in (
                _rest_test(client, name, input="hi"),
                _tool(mcp, "test_script", name=name, input="hi"),
            ):
                assert answer["path"] == str(path), answer
                assert json.loads(answer["stdout"]) == expected, name
    listed_below = _listed(monkeypatch)
    monkeypatch.chdir(project.root)
    assert listed_below == _listed(monkeypatch)
    for rows in listed_below:
        assert {"cat/who.py", "a/b/deep.py"} <= set(rows), sorted(rows)


# AC-4: the two commands


def test_scripts_list_and_show_are_gone_and_test_stays(project: _Project) -> None:
    for command in (("list",), ("show", "cat/who.py")):
        result = _cli("scripts", *command)
        assert result.exit_code == 2, f"{command}: {result.output}"

    group = _cli("scripts", "--help")
    assert group.exit_code == 0, group.output
    listed = group.output.split("Commands:")[1]
    commands = set(re.findall(r"^  (\S+)", listed, re.M))
    assert "test" in commands
    assert "list" not in commands
    assert "show" not in commands


def test_init_does_not_name_the_removed_commands(project: _Project) -> None:
    for arguments in (("init", "--help"), ("init",)):
        result = _cli(*arguments)

        assert result.exit_code == 0, result.output
        assert not re.search(r"scripts\s+(list|show)\b", result.output), result.output


def _bash_blocks(document: Path) -> Iterator[list[str]]:
    for block in re.findall(
        r"^```(?:bash|sh|shell)\n(.*?)^```", document.read_text(), re.M | re.S
    ):
        yield block.replace("\\\n", " ").splitlines()


def _reports_failure(output: str) -> bool:
    """A script can exit 0 and still print ``"success": false``."""
    start = re.search(r"^\{", output, re.M)
    if start is None:
        return False
    try:
        printed, _ = json.JSONDecoder().raw_decode(output, start.start())
    except json.JSONDecodeError:
        return False
    return printed.get("success") is False


def test_documented_scripts_test_examples_run_as_written(
    tmp_path: Path, project: _Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = [_REPO / "README.md", *sorted((_REPO / "docs").glob("*.md"))]
    removed = {
        document.name
        for document in documents
        if re.search(r"scripts\s+(list|show)\b", document.read_text())
    }
    assert not removed
    examples = 0
    failures = []
    for document in documents:
        for number, block in enumerate(_bash_blocks(document)):
            if not any("llm-orc scripts test" in line for line in block):
                continue
            fresh = tmp_path / f"fresh-{document.stem}-{number}"
            fresh.mkdir()
            monkeypatch.chdir(fresh)
            assert _cli("init").exit_code == 0
            for line in (line.strip() for line in block):
                if line.startswith(("echo ", "printf ", "mkdir ")):
                    subprocess.run(["bash", "-c", line], check=True)
                if not line.startswith("llm-orc scripts test"):
                    continue
                examples += 1
                result = _cli(*shlex.split(line, comments=True)[1:])
                if result.exit_code != 0 or _reports_failure(result.output):
                    failures.append(f"{document.name}: {line}: {result.output}")

    assert examples, "no documented scripts test example"
    assert not failures, "\n".join(failures)


# AC-5: the script operations


def test_an_argument_no_operation_declares_is_refused(project: _Project) -> None:
    project.script("cat/who.py")
    before = sorted(project.scripts.rglob("*"))

    with _client() as client:
        mcp = _Mcp(client)
        calls: list[tuple[str, dict[str, Any]]] = [
            ("list_scripts", {}),
            ("get_script", {"name": "cat/who.py"}),
            ("test_script", {"name": "cat/who.py", "input": "hi"}),
            ("create_script", {"name": "made/new.py"}),
            ("delete_script", {"name": "cat/who.py", "confirm": True}),
        ]
        for tool, arguments in calls:
            assert "stray" in _refusal(mcp, tool, **arguments, stray=1), tool
        assert sorted(project.scripts.rglob("*")) == before

        for response in (
            client.get("/api/scripts?stray=1"),
            client.get(_url("cat/who.py") + "?stray=1"),
            client.post(_url("cat/who.py", "/test"), json={"input": "x", "stray": 1}),
        ):
            assert response.status_code == 422, response.text
            assert "stray" in response.text


def test_each_route_offers_and_answers_what_its_tool_does(project: _Project) -> None:
    mine = ("top.py", "cat/who.py", "cat/sub/deep.py", "other/x.py", "cathedral/z.py")
    for name in mine:
        project.script(name)
    second = _Project(project.root.parent / "second")
    theirs = [str(second.script(n)) for n in ("cat/who.py", "theirs.py")]

    with _client() as client:
        mcp = _Mcp(client)
        offered = {
            tool: set(mcp.input_schema(tool)["properties"])
            for tool in (
                "list_scripts",
                "get_script",
                "test_script",
                "create_script",
                "delete_script",
            )
        }
        assert offered == {
            "list_scripts": {"category"},
            "get_script": {"name"},
            "test_script": {"name", "input", "parameters"},
            "create_script": {"name", "template", "scope"},
            "delete_script": {"name", "confirm", "scope"},
        }

        spec = client.get("/openapi.json").json()
        routes: dict[tuple[str, str], set[str]] = {}
        for path, methods in spec["paths"].items():
            if not path.startswith("/api/scripts"):
                continue
            for method, operation in methods.items():
                taken = {p["name"] for p in operation.get("parameters", [])}
                if "requestBody" in operation:
                    content = operation["requestBody"]["content"]
                    ref = content["application/json"]["schema"]["$ref"]
                    model = spec["components"]["schemas"][ref.rsplit("/", 1)[1]]
                    taken |= set(model["properties"])
                routes[(method, path)] = taken
        assert routes == {
            ("get", "/api/scripts"): offered["list_scripts"],
            ("get", "/api/scripts/{name}"): offered["get_script"],
            ("post", "/api/scripts/{name}/test"): offered["test_script"],
        }

        listed = client.get("/api/scripts?category=cat")
        assert listed.status_code == 200, listed.text
        assert listed.json() == _tool(mcp, "list_scripts", category="cat")
        assert sorted(_rows(listed.json()["scripts"])) == [
            "cat/sub/deep.py",
            "cat/who.py",
        ]
        assert _rest_get(client, "cat/who.py") == _tool(
            mcp, "get_script", name="cat/who.py"
        )
        assert _rest_test(client, "cat/who.py", input="hi") == _tool(
            mcp, "test_script", name="cat/who.py", input="hi"
        )

        _tool(mcp, "set_project", path=str(second.root))
        for rows in (
            client.get("/api/scripts").json()["scripts"],
            _tool(mcp, "list_scripts")["scripts"],
        ):
            listed_there = _rows(rows)
            assert "other/x.py" not in listed_there, sorted(listed_there)
            assert listed_there["theirs.py"]["path"] == theirs[1]
        for name, path in zip(("cat/who.py", "theirs.py"), theirs, strict=True):
            assert _rest_get(client, name)["path"] == path
            assert _tool(mcp, "get_script", name=name)["path"] == path
            for answer in (
                _rest_test(client, name, input="hi"),
                _tool(mcp, "test_script", name=name, input="hi"),
            ):
                assert answer["path"] == path, answer
                assert json.loads(answer["stdout"])["file"] == path, answer


def test_a_missing_script_is_404_and_the_answer_names_it(project: _Project) -> None:
    with _client() as client:
        mcp = _Mcp(client)
        for name in ("nope.py", "cat/nope.py", "a/b/nope.sh"):
            for response in (
                client.get(_url(name)),
                client.post(_url(name, "/test"), json={"input": "hi"}),
            ):
                assert response.status_code == 404, f"{name}: {response.text}"
                assert name in response.text
            assert name in _refusal(mcp, "get_script", name=name)
            assert name in _refusal(mcp, "test_script", name=name, input="hi")


def test_a_script_is_created_listed_tested_and_deleted_by_one_name(
    project: _Project,
) -> None:
    name = "made/deeper/new.py"

    with _client() as client:
        mcp = _Mcp(client)
        created = _tool(mcp, "create_script", name=name)
        path = project.scripts / name
        assert created["path"] == str(path)
        assert path.is_file()
        assert _rows(_tool(mcp, "list_scripts")["scripts"])[name]["path"] == str(path)
        tested = _tool(mcp, "test_script", name=name, input="marker-input")
        assert tested["success"] is True, tested
        assert tested["path"] == str(path)
        # The basic template echoes stdin, which is what a run sends.
        assert json.loads(tested["stdout"])["input"] == "marker-input"

        path.write_text("# mine\n")
        _refusal(mcp, "create_script", name=name)
        _refusal(mcp, "delete_script", name=name)
        assert path.read_text() == "# mine\n"
        other = resolve_global_config_dir() / "scripts" / name
        made = _tool(mcp, "create_script", name=name, scope="global")
        assert made["path"] == str(other)
        assert other.is_file()
        _tool(mcp, "delete_script", name=name, confirm=True, scope="global")
        assert not other.exists()
        assert path.read_text() == "# mine\n"

        _tool(mcp, "delete_script", name=name, confirm=True)
        assert not path.exists()
        assert name not in _rows(_tool(mcp, "list_scripts")["scripts"])

        _refusal(mcp, "create_script", name="made/no-ending")
        assert not (project.scripts / "made" / "no-ending").exists()
