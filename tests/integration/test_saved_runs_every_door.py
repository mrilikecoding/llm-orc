"""Saved runs, as the terminal, REST and the agents' tools answer for them.

Every run is made by running a script-only ensemble, through ``llm-orc
invoke`` or the MCP ``invoke`` tool. Every answer comes from the CLI, the
served app or its /mcp route. Files on disk are only read, to say which runs
exist, except where a test cuts a record short to damage it.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result
from fastapi.testclient import TestClient

import llm_orc.web.api as web_api
from llm_orc.cli import cli
from tests.unit.web.test_api_mcp import _ACCEPT_HEADERS, _initialize
from tests.unit.web.test_api_profile_operations import _client, _Mcp

pytestmark = pytest.mark.usefixtures("restored_signal_handlers")

_LONG = "x" * 300

_ECHO = f"""import json, sys
print(json.dumps({{"data": "{_LONG} " + sys.stdin.read()}}))
"""

_BROKEN = """import sys
sys.exit("broken on purpose")
"""

_NO_SUCH_RUN = "20200101-000000-000"

# Each ensemble file with the name it declares. ``idle`` is never run.
_ENSEMBLES = {
    "top": "top",
    "grp/nested": "nested",
    "grp/deep/below": "below",
    "file-name": "other-name",
    "grp/top": "top",
    "mixed": "mixed",
    "idle": "idle",
}

_NAMES = {"top", "grp/nested", "grp/deep/below", "other-name", "grp/top", "mixed"}


@dataclass(frozen=True)
class _Project:
    root: Path

    @property
    def artifacts(self) -> Path:
        return self.root / ".llm-orc" / "artifacts"

    def records(self) -> dict[str, Path]:
        """Every saved run's record, by the run's id."""
        return {
            path.parent.relative_to(self.artifacts).as_posix(): path
            for path in sorted(self.artifacts.rglob("execution.json"))
            if "latest" not in path.parts
        }

    def runs(self, name: str) -> list[str]:
        """The run ids of one ensemble, oldest first."""
        return [run for run in self.records() if run.rsplit("/", 1)[0] == name]

    def files(self) -> dict[str, bytes]:
        return {
            str(path): path.read_bytes() if path.is_file() else b""
            for path in self.root.rglob("*")
        }


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Project:
    root = tmp_path / "project"
    scripts = root / ".llm-orc" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "echo.py").write_text(_ECHO)
    (scripts / "broken.py").write_text(_BROKEN)
    for file, name in _ENSEMBLES.items():
        target = root / ".llm-orc" / "ensembles" / f"{file}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        second = "  - name: second\n    script: broken.py\n"
        target.write_text(
            f"name: {name}\ndescription: saved runs\nagents:\n"
            f"  - name: first\n    script: echo.py\n"
            f"{second if name == 'mixed' else ''}"
        )
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / "library"))
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    return _Project(root)


def _cli(*arguments: str) -> Result:
    return CliRunner().invoke(cli, list(arguments))


def _invoke(project: _Project, ensemble: str, data: str = "hi") -> str:
    """One run by ``llm-orc invoke``; answers the new run's id."""
    before = set(project.records())
    result = _cli("invoke", ensemble, data, "--output-format", "json")
    new = set(project.records()) - before
    assert len(new) == 1, result.output
    return new.pop()


def _call_with_notifications(
    client: TestClient, tool: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    """A tool call that sends notifications before its result."""
    _, session = _initialize(client)
    response = client.post(
        "/mcp",
        headers={**_ACCEPT_HEADERS, "mcp-session-id": session},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        },
    )
    messages = [
        json.loads(line.removeprefix("data:"))
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    return next(dict(m["result"]) for m in messages if "result" in m)


def _invoke_streamed(project: _Project, ensemble: str) -> list[str]:
    """One run by the MCP ``invoke`` tool; answers the ids it saved."""
    before = set(project.records())
    with _client() as client:
        result = _call_with_notifications(
            client, "invoke", {"ensemble_name": ensemble, "input_data": "hi"}
        )
    assert result.get("isError") is not True, result
    new = sorted(set(project.records()) - before)
    assert any("agents" in json.loads(project.records()[r].read_text()) for r in new), (
        result
    )
    return new


def _rows(answer: Any) -> list[Any]:
    """The list a tool answered with, under whatever single key."""
    if isinstance(answer, list):
        return answer
    lists = [value for value in answer.values() if isinstance(value, list)]
    assert len(lists) == 1, answer
    return list(lists[0])


def _answer(mcp: _Mcp, tool: str, arguments: dict[str, Any]) -> Any:
    result = mcp.call(tool, arguments)
    assert result.get("isError") is not True, result
    return result["structuredContent"]


def _get(client: TestClient, path: str = "") -> Any:
    url = f"/api/artifacts/{path}" if path else "/api/artifacts"
    response = client.get(url)
    assert response.status_code == 200, f"{url}: {response.text}"
    assert response.headers["content-type"].startswith("application/json"), url
    return response.json()


def _names(rows: list[Any]) -> list[str]:
    return sorted(row["name"] for row in rows)


def _timestamps(rows: list[Any]) -> list[str]:
    return [str(row["id"]).rsplit("/", 1)[-1] for row in rows]


def _cut_short(record: Path) -> None:
    text = record.read_text()
    record.write_text(text[: len(text) // 2])


# AC-1


def test_every_listed_name_and_run_opens_in_all_three(project: _Project) -> None:
    for ensemble in ("top", "grp/nested", "grp/nested", "grp/deep/below"):
        _invoke(project, ensemble)
    for ensemble in ("other-name", "grp/top", "mixed"):
        _invoke(project, ensemble)
    _invoke_streamed(project, "grp/nested")
    runs = set(project.records())
    terminal = _names(json.loads(_cli("artifacts", "list", "--format", "json").output))

    with _client() as client:
        mcp = _Mcp(client)
        rest = _names(_get(client))
        agents = _names(_rows(_answer(mcp, "list_artifacts", {})))

        assert rest == agents == terminal == sorted(_NAMES)
        for name in terminal:
            expected = sorted(r.rsplit("/", 1)[1] for r in project.runs(name))
            listed = _get(client, name)
            offered = _rows(_answer(mcp, "list_artifact_runs", {"ensemble_name": name}))
            assert sorted(_timestamps(listed)) == expected, name
            assert sorted(_timestamps(offered)) == expected, name
            assert _cli("artifacts", "show", name).exit_code == 0, name

        for run in sorted(runs):
            name, stamp = run.rsplit("/", 1)
            shown = _cli("artifacts", "show", name, "--execution", stamp)
            assert shown.exit_code == 0, f"{run}: {shown.output}"
            assert _get(client, run)["agents"], run
            assert _answer(mcp, "read_artifact", {"artifact_id": run})["agents"], run


def test_the_runs_a_cleanup_dry_run_names_open(project: _Project) -> None:
    for ensemble in ("top", "grp/nested", "grp/nested", "grp/deep/below"):
        _invoke(project, ensemble)
    runs = sorted(project.records())

    with _client() as client:
        mcp = _Mcp(client)
        everything = _answer(mcp, "cleanup_artifacts", {"older_than_days": 0})
        one = _answer(
            mcp,
            "cleanup_artifacts",
            {"ensemble_name": "grp/nested", "older_than_days": 0},
        )

        assert sorted(everything["would_delete"]) == runs
        assert sorted(one["would_delete"]) == project.runs("grp/nested")
        for run in everything["would_delete"]:
            name, stamp = run.rsplit("/", 1)
            assert _get(client, run)["agents"], run
            assert _answer(mcp, "read_artifact", {"artifact_id": run})["agents"], run
            assert _cli("artifacts", "show", name, "--execution", stamp).exit_code == 0

    assert sorted(project.records()) == runs


def test_a_damaged_run_is_listed_as_unreadable_and_asking_says_so(
    project: _Project,
) -> None:
    older = _invoke(project, "grp/nested", "older-input")
    newer = _invoke(project, "grp/nested", "newer-input")
    _cut_short(project.records()[newer])

    with _client() as client:
        mcp = _Mcp(client)
        listed = _get(client, "grp/nested")
        rest = client.get(f"/api/artifacts/{newer}")
        tool = mcp.call("read_artifact", {"artifact_id": newer})

        assert _timestamps(listed) == [
            newer.rsplit("/", 1)[1],
            older.rsplit("/", 1)[1],
        ]
        assert [row["status"] for row in listed] == ["unreadable", "completed"]
        assert rest.status_code == 400, rest.text
        assert newer in rest.json()["error"]
        assert tool.get("isError") is True, tool
        assert newer in tool["content"][0]["text"]

    newest = _cli("artifacts", "show", "grp/nested")
    assert newest.exit_code == 0, newest.output
    assert "older-input" in newest.output
    asked = _cli(
        "artifacts", "show", "grp/nested", "--execution", newer.rsplit("/", 1)[1]
    )
    assert asked.exit_code != 0
    assert "grp/nested" in asked.output

    _cut_short(project.records()[older])
    damaged = _cli("artifacts", "show", "grp/nested")
    never_run = _cli("artifacts", "show", "idle")
    assert damaged.exit_code != 0
    assert "grp/nested" in damaged.output
    assert damaged.output.replace("grp/nested", "") != never_run.output.replace(
        "idle", ""
    )


# AC-2


def _assert_says_when(output: str, record: dict[str, Any]) -> None:
    """The output holds the run's date and time, local or UTC."""
    if "metadata" in record:
        started = record["metadata"]["started_at"]
        local = datetime.datetime.fromtimestamp(started)
    else:
        local = datetime.datetime.fromisoformat(record["timestamp"])
    moments = (local, local.astimezone(datetime.UTC))
    patterns = [f"{m:%Y-%m-%d}[T ]{m:%H:%M}" for m in moments]
    assert any(re.search(p, output) for p in patterns), output


def test_show_prints_when_status_and_each_agents_whole_result_and_error(
    project: _Project,
) -> None:
    run = _invoke(project, "mixed", "marker-input")
    record = json.loads(project.records()[run].read_text())
    error = record["results"]["second"]["error"]

    result = _cli("artifacts", "show", "mixed")

    assert result.exit_code == 0, result.output
    _assert_says_when(result.output, record)
    assert "completed_with_errors" in result.output
    assert _LONG in result.output
    assert "marker-input" in result.output
    assert error in result.output
    rest = result.output.replace(error, "")
    assert re.search(r"first\b.*?\bsuccess\b", rest, re.DOTALL), result.output
    assert re.search(r"second\b.*?\bfailed\b", rest, re.DOTALL), result.output


def test_show_prints_the_runs_the_streamed_path_saves(project: _Project) -> None:
    saved = _invoke_streamed(project, "mixed")

    for run in saved:
        record = json.loads(project.records()[run].read_text())
        result = _cli(
            "artifacts", "show", "mixed", "--execution", run.rsplit("/", 1)[1]
        )

        assert result.exit_code == 0, result.output
        _assert_says_when(result.output, record)
        assert "completed_with_errors" in result.output
        assert _LONG in result.output
        error = record["results"]["second"]["error"]
        assert error in result.output
        rest = result.output.replace(error, "")
        assert re.search(r"first\b.*?\bsuccess\b", rest, re.DOTALL), result.output
        assert re.search(r"second\b.*?\bfailed\b", rest, re.DOTALL), result.output


def test_show_picks_the_named_run_and_else_the_newest_left(
    project: _Project,
) -> None:
    older = _invoke(project, "grp/nested", "older-input")
    newer = _invoke(project, "grp/nested", "newer-input")

    named = _cli(
        "artifacts", "show", "grp/nested", "--execution", older.rsplit("/", 1)[1]
    )
    newest = _cli("artifacts", "show", "grp/nested")

    assert "older-input" in named.output, named.output
    assert "newer-input" not in named.output
    assert "newer-input" in newest.output, newest.output
    assert "older-input" not in newest.output

    with _client() as client:
        _answer(
            _Mcp(client), "delete_artifact", {"artifact_id": newer, "confirm": True}
        )
    left = _cli("artifacts", "show", "grp/nested")

    assert left.exit_code == 0, left.output
    assert "older-input" in left.output


# AC-3


@pytest.mark.parametrize(
    ("method", "name"),
    [
        pytest.param(method, name, id=f"{method}-{case}")
        for method in ("GET", "DELETE", "POST")
        for case, name in (
            ("missing-run", f"top/{_NO_SUCH_RUN}"),
            ("no-runs", "idle"),
            ("missing-nested-ensemble", "grp/ghost"),
            ("missing-nested-run", f"grp/nested/{_NO_SUCH_RUN}"),
        )
    ],
)
def test_what_does_not_exist_is_a_404_that_names_it(
    method: str, name: str, project: _Project
) -> None:
    _invoke(project, "top")
    _invoke(project, "grp/nested")
    before = sorted(project.records())
    suffix = "/analyze" if method == "POST" else ""

    with _client() as client:
        response = client.request(method, f"/api/artifacts/{name}{suffix}")

    assert response.status_code == 404, response.text
    assert name in response.json()["error"]
    assert sorted(project.records()) == before


def test_deleting_an_ensemble_name_in_a_subfolder_deletes_nothing(
    project: _Project,
) -> None:
    _invoke(project, "grp/nested")
    _invoke(project, "grp/nested")
    before = sorted(project.records())

    with _client() as client:
        tool = _Mcp(client).call(
            "delete_artifact", {"artifact_id": "grp/nested", "confirm": True}
        )
        rest = client.delete("/api/artifacts/grp/nested")

    assert sorted(project.records()) == before
    assert tool.get("isError") is True, tool
    assert "grp/nested" in tool["content"][0]["text"]
    assert rest.status_code == 404, rest.text
    assert "grp/nested" in rest.json()["error"]


def test_a_nested_name_that_leads_out_of_the_artifacts_folder_is_a_400(
    project: _Project,
) -> None:
    _invoke(project, "grp/nested")

    with _client() as client:
        response = client.get("/api/artifacts/grp/%2E%2E/%2E%2E/ensembles")

    assert response.status_code == 400, response.text


# AC-4


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        pytest.param("list_artifacts", {}, id="list"),
        pytest.param("list_artifact_runs", {"ensemble_name": "grp/nested"}, id="runs"),
        pytest.param("read_artifact", {"artifact_id": "{run}"}, id="read"),
        pytest.param("analyze_execution", {"artifact_id": "{run}"}, id="analyze"),
        pytest.param(
            "delete_artifact", {"artifact_id": "{run}", "confirm": True}, id="delete"
        ),
        pytest.param(
            "cleanup_artifacts",
            {"older_than_days": 0, "dry_run": False},
            id="cleanup",
        ),
    ],
)
def test_an_artifact_tool_refuses_an_argument_it_does_not_declare(
    tool: str, arguments: dict[str, Any], project: _Project
) -> None:
    run = _invoke(project, "top")
    sent = {k: run if v == "{run}" else v for k, v in arguments.items()}

    with _client() as client:
        result = _Mcp(client).call(tool, {**sent, "scpoe": "global"})

    assert result.get("isError") is True, result
    assert "scpoe" in result["content"][0]["text"]
    assert list(project.records()) == [run]


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        pytest.param("GET", "/api/artifacts?scpoe=x", None, id="list"),
        pytest.param("GET", "/api/artifacts/grp/nested?scpoe=x", None, id="runs"),
        pytest.param("GET", "/api/artifacts/{run}?scpoe=x", None, id="read"),
        pytest.param("DELETE", "/api/artifacts/{run}?scpoe=x", None, id="delete"),
        pytest.param(
            "DELETE", "/api/artifacts/{run}", {"scpoe": "x"}, id="delete-body"
        ),
        pytest.param(
            "POST", "/api/artifacts/{run}/analyze?scpoe=x", None, id="analyze"
        ),
        pytest.param(
            "POST", "/api/artifacts/{run}/analyze", {"scpoe": "x"}, id="analyze-body"
        ),
    ],
)
def test_an_artifact_route_answers_422_to_what_it_does_not_declare(
    method: str, url: str, body: dict[str, Any] | None, project: _Project
) -> None:
    run = _invoke(project, "grp/nested")

    with _client() as client:
        response = client.request(method, url.replace("{run}", run), json=body)

    assert response.status_code == 422, response.text
    assert list(project.records()) == [run]


_ROUTED_TOOLS = (
    "list_artifacts",
    "list_artifact_runs",
    "read_artifact",
    "analyze_execution",
    "delete_artifact",
)


def _route_fields(document: dict[str, Any], route: dict[str, Any]) -> set[str]:
    """The names a route takes, in its path, query and body."""
    fields = {parameter["name"] for parameter in route.get("parameters", [])}
    if body := route.get("requestBody"):
        schema = body["content"]["application/json"]["schema"]
        if reference := schema.get("$ref"):
            schema = document["components"]["schemas"][reference.rsplit("/", 1)[1]]
        fields |= set(schema.get("properties", {}))
    return fields


def test_each_artifact_route_offers_what_its_tool_offers(project: _Project) -> None:
    with _client() as client:
        listed = _Mcp(client)._request("tools/list", {})["tools"]
        document = client.get("/openapi.json").json()

    tools = {tool["name"]: tool for tool in listed}
    assert set(_ROUTED_TOOLS) <= set(tools)
    routes = [
        (method, route)
        for path, methods in document["paths"].items()
        if path.startswith("/api/artifacts")
        for method, route in methods.items()
    ]
    described = {tools[name]["description"]: name for name in _ROUTED_TOOLS}
    assert sorted(route.get("description", "") for _, route in routes) == sorted(
        described
    )
    for method, route in routes:
        tool = tools[described[route["description"]]]
        offered = set(tool["inputSchema"].get("properties", {}))
        if method == "delete":
            offered -= {"confirm"}
        assert _route_fields(document, route) == offered, tool["name"]


def test_each_artifact_route_answers_what_its_tool_answers(
    project: _Project,
) -> None:
    first = _invoke(project, "grp/nested")
    second = _invoke(project, "grp/nested")

    with _client() as client:
        mcp = _Mcp(client)
        assert _rows(_answer(mcp, "list_artifacts", {})) == _get(client)
        offered = _answer(mcp, "list_artifact_runs", {"ensemble_name": "grp/nested"})
        assert _rows(offered) == _get(client, "grp/nested")
        read = _answer(mcp, "read_artifact", {"artifact_id": first})
        assert read == _get(client, first)
        analyzed = client.post(f"/api/artifacts/{first}/analyze")
        assert analyzed.status_code == 200, analyzed.text
        assert _answer(mcp, "analyze_execution", {"artifact_id": first}) == (
            analyzed.json()
        )
        over_rest = client.delete(f"/api/artifacts/{first}")
        over_mcp = _answer(
            mcp, "delete_artifact", {"artifact_id": second, "confirm": True}
        )

    assert over_rest.status_code == 200, over_rest.text
    assert over_rest.json() == {"deleted": True, "artifact_id": first}
    assert over_mcp == {"deleted": True, "artifact_id": second}
    assert not project.records()


# AC-5


def test_the_terminal_prints_the_services_answers_and_writes_nothing(
    project: _Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _invoke(project, "top")
    run = _invoke(project, "grp/nested")
    before = project.files()
    untouched = tmp_path / "untouched"
    untouched.mkdir()

    with monkeypatch.context() as patched:
        patched.setenv("XDG_CONFIG_HOME", str(untouched / "config"))
        patched.setenv("XDG_STATE_HOME", str(untouched / "state"))
        listed = _cli("artifacts", "list", "--format", "json")
        shown = _cli("artifacts", "show", "grp/nested", "--format", "json")

    assert project.files() == before
    assert not list(untouched.rglob("*"))
    assert listed.exit_code == 0, listed.output
    assert shown.exit_code == 0, shown.output
    assert {"id", "timestamp", "agents"} <= set(json.loads(shown.output))
    with _client() as client:
        assert json.loads(listed.output) == _get(client)
        assert json.loads(shown.output) == _get(client, run)


def test_the_terminal_refuses_what_the_service_refuses_in_its_words(
    project: _Project,
) -> None:
    _invoke(project, "grp/nested", "linked-input")
    damaged = _invoke(project, "grp/top")
    _cut_short(project.records()[damaged])
    (project.artifacts / "alias").symlink_to(project.artifacts / "grp" / "nested")
    name, stamp = damaged.rsplit("/", 1)

    listed = _cli("artifacts", "list", "--format", "json")
    linked = _cli("artifacts", "show", "alias")
    broken = _cli("artifacts", "show", name, "--execution", stamp)
    with _client() as client:
        refused_link = client.get("/api/artifacts/alias")
        refused_run = client.get(f"/api/artifacts/{damaged}")

    assert "alias" not in _names(json.loads(listed.output))
    assert refused_link.status_code == 400, refused_link.text
    assert linked.exit_code != 0, linked.output
    assert "linked-input" not in linked.output
    assert refused_link.json()["error"] in linked.output
    assert refused_run.status_code == 400, refused_run.text
    assert broken.exit_code != 0, broken.output
    assert refused_run.json()["error"] in broken.output
