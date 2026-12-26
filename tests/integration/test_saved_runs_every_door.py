"""Saved runs, as the terminal, REST and the agents' tools answer for them.

Every run is made by running a script-only ensemble, through ``llm-orc
invoke`` or the MCP ``invoke`` tool. Every answer comes from the CLI, the
served app or its /mcp route. Files on disk are only read, to say which runs
exist, except where a test cuts a record short to damage it or sets a run
folder's time back to age it.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import time
from collections.abc import Iterator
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

_ITEMS = """print('["alpha-item", "beta-item"]')
"""

_MARK = """import json, sys
print(json.dumps({"data": "fanned<" + sys.stdin.read() + ">"}))
"""

# One agent that fans out over a list, and one skipped for a failed dependency.
_FAN = """name: fan
description: saved runs
agents:
  - name: items
    script: items.py
  - name: fanned
    script: mark.py
    depends_on: [items]
    fan_out: true
  - name: broke
    script: broken.py
  - name: gated
    script: echo.py
    depends_on: [broke]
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
    (scripts / "items.py").write_text(_ITEMS)
    (scripts / "mark.py").write_text(_MARK)
    for file, name in _ENSEMBLES.items():
        target = root / ".llm-orc" / "ensembles" / f"{file}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        second = "  - name: second\n    script: broken.py\n"
        target.write_text(
            f"name: {name}\ndescription: saved runs\nagents:\n"
            f"  - name: first\n    script: echo.py\n"
            f"{second if name == 'mixed' else ''}"
        )
    (root / ".llm-orc" / "ensembles" / "fan.yaml").write_text(_FAN)
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / "library"))
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    return _Project(root)


@pytest.fixture
def local_zone() -> Iterator[None]:
    """A zone well off UTC, so a UTC time cannot pass for the local one."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("TZ", "Asia/Kolkata")
        time.tzset()
        yield
    time.tzset()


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


def _invoke_streamed(project: _Project, ensemble: str, data: str = "hi") -> list[str]:
    """One run by the MCP ``invoke`` tool; answers the ids it saved."""
    before = set(project.records())
    with _client() as client:
        result = _call_with_notifications(
            client, "invoke", {"ensemble_name": ensemble, "input_data": data}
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


def _record(project: _Project, run: str) -> dict[str, Any]:
    return dict(json.loads(project.records()[run].read_text()))


def _started(record: dict[str, Any]) -> datetime.datetime:
    """When a saved run started, in the local zone."""
    if "metadata" in record:
        started = record["metadata"]["started_at"]
        return datetime.datetime.fromtimestamp(started).astimezone()
    return datetime.datetime.fromisoformat(record["timestamp"]).astimezone()


def _assert_is_start(text: Any, record: dict[str, Any]) -> None:
    """An ISO time that is the run's start; without a zone it reads as local."""
    assert isinstance(text, str), text
    moment = datetime.datetime.fromisoformat(text).astimezone()
    assert abs((moment - _started(record)).total_seconds()) < 5, text


def _age(project: _Project, run: str, days: int) -> None:
    then = time.time() - days * 24 * 60 * 60
    os.utime(project.records()[run].parent, (then, then))


def _assert_opens_that_run(
    client: TestClient, mcp: _Mcp, run: str, inputs: dict[str, str]
) -> None:
    """All three doors answer with this run's input and no other run's."""
    others = set(inputs.values()) - {inputs[run]}
    shown = _cli("artifacts", "show", run)
    assert shown.exit_code == 0, f"{run}: {shown.output}"
    answers = [
        shown.output,
        json.dumps(_get(client, run)["agents"]),
        json.dumps(_answer(mcp, "read_artifact", {"artifact_id": run})["agents"]),
    ]
    for answer in answers:
        assert inputs[run] in answer, run
        assert not any(other in answer for other in others), run


def _assert_keeps_the_record(answer: dict[str, Any], record: dict[str, Any]) -> None:
    """Nothing saved is taken away, and each agent is as it was saved."""
    filled = {"id", "artifact_id", "timestamp", "duration", "agents"}
    for key in set(record) - filled:
        assert answer.get(key) == record[key], key
    agents = {agent["name"]: agent for agent in answer["agents"]}
    assert set(agents) == set(record["results"])
    for name, saved in record["results"].items():
        assert agents[name]["status"] == saved["status"], name
        if saved["status"] == "failed":
            assert agents[name]["error"] == saved["error"], name
        else:
            assert agents[name]["result"] == saved["response"], name
    zoned = datetime.datetime.fromisoformat(answer["timestamp"])
    assert zoned.tzinfo is not None, answer["timestamp"]
    _assert_is_start(answer["timestamp"], record)


def _cut_short(record: Path) -> None:
    text = record.read_text()
    record.write_text(text[: len(text) // 2])


# Names, ids and damaged runs


def test_every_listed_name_and_run_opens_in_all_three(
    project: _Project, local_zone: None
) -> None:
    ensembles = ["top", "grp/nested", "grp/nested", "grp/deep/below"]
    ensembles += ["other-name", "grp/top", "mixed"]
    inputs = {
        _invoke(project, ensemble, f"input-{number:02d}"): f"input-{number:02d}"
        for number, ensemble in enumerate(ensembles)
    }
    for run in _invoke_streamed(project, "grp/nested", "input-streamed"):
        inputs[run] = "input-streamed"
    runs = set(project.records())
    terminal = _names(json.loads(_cli("artifacts", "list", "--format", "json").output))
    plain = _cli("artifacts", "list")

    assert plain.exit_code == 0, plain.output
    for name in _NAMES:
        alone = rf"(?<![\w/-]){re.escape(name)}(?![\w/-])"
        assert re.search(alone, plain.output), f"{name}: {plain.output}"

    with _client() as client:
        mcp = _Mcp(client)
        ensemble_rows = _get(client)
        rest = _names(ensemble_rows)
        agents = _names(_rows(_answer(mcp, "list_artifacts", {})))

        assert rest == agents == terminal == sorted(_NAMES)
        for row in ensemble_rows:
            stamps = sorted(r.rsplit("/", 1)[1] for r in project.runs(row["name"]))
            assert row["executions_count"] == len(stamps), row
            assert row["latest_execution"] == stamps[-1], row
        for name in terminal:
            expected = sorted(r.rsplit("/", 1)[1] for r in project.runs(name))
            listed = _get(client, name)
            offered = _rows(_answer(mcp, "list_artifact_runs", {"ensemble_name": name}))
            assert sorted(_timestamps(listed)) == expected, name
            assert sorted(_timestamps(offered)) == expected, name
            for rows in (listed, offered):
                ids = sorted(row["artifact_id"] for row in rows)
                assert ids == project.runs(name), name
                for row in rows:
                    record = _record(project, row["artifact_id"])
                    _assert_is_start(row["timestamp"], record)
                    if "metadata" in record:
                        saved = record["metadata"].get("duration")
                        assert row["duration"] == saved, row
                    _assert_opens_that_run(client, mcp, row["artifact_id"], inputs)
            newest = _cli("artifacts", "show", name)
            assert newest.exit_code == 0, f"{name}: {newest.output}"
            assert inputs[project.runs(name)[-1]] in newest.output, name

        for run in sorted(runs):
            name, stamp = run.rsplit("/", 1)
            shown = _cli("artifacts", "show", name, "--execution", stamp)
            assert shown.exit_code == 0, f"{run}: {shown.output}"
            assert inputs[run] in shown.output, run
            _assert_opens_that_run(client, mcp, run, inputs)
            assert _get(client, run)["artifact_id"] == run

        [mixed] = project.runs("mixed")
        record = _record(project, mixed)
        _assert_keeps_the_record(_get(client, mixed), record)
        _assert_keeps_the_record(
            _answer(mcp, "read_artifact", {"artifact_id": mixed}), record
        )
        analysis = _answer(mcp, "analyze_execution", {"artifact_id": mixed})
        assert analysis["analysis"] == {
            "total_agents": 2,
            "successful_agents": 1,
            "failed_agents": 1,
        }

        nested = project.runs("grp/nested")
        stamps = sorted(run.rsplit("/", 1)[1] for run in nested)
        rows = mcp.read_resource("llm-orc://artifacts/grp%2Fnested")
        assert sorted(_timestamps(rows)) == stamps
        record_read = mcp.read_resource(f"llm-orc://artifact/grp%2Fnested/{stamps[0]}")
        assert inputs[nested[0]] in json.dumps(record_read["agents"])
        metrics = mcp.read_resource("llm-orc://metrics/grp%2Fnested")
        assert metrics["total_executions"] == len(nested)


def test_the_runs_a_cleanup_dry_run_names_open(project: _Project) -> None:
    ensembles = ("top", "grp/nested", "grp/nested", "grp/deep/below")
    inputs = {
        _invoke(project, ensemble, f"input-{number:02d}"): f"input-{number:02d}"
        for number, ensemble in enumerate(ensembles)
    }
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
            _assert_opens_that_run(client, mcp, run, inputs)
        assert sorted(project.records()) == runs

        fresh = _answer(mcp, "cleanup_artifacts", {"dry_run": False})
        assert fresh["deleted"] == []
        assert sorted(project.records()) == runs

        old, recent = project.runs("grp/nested")
        _age(project, old, days=40)
        _age(project, recent, days=20)
        aged = _answer(mcp, "cleanup_artifacts", {"dry_run": False})

    assert aged["deleted"] == [old]
    assert sorted(project.records()) == [run for run in runs if run != old]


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
    assert never_run.exit_code != 0, never_run.output
    assert "idle" in never_run.output
    assert damaged.output.replace("grp/nested", "") != never_run.output.replace(
        "idle", ""
    )


# What the terminal shows of a run


def _assert_says_when(output: str, record: dict[str, Any]) -> None:
    """The local date and time with its zone, or UTC that says it is UTC."""
    local = _started(record)
    utc = local.astimezone(datetime.UTC)
    offset = f"{local:%z}"
    local_zone = rf"(?:(?:UTC|GMT)?{re.escape(offset[:3])}:?{offset[3:]}|{local:%Z}\b)"
    utc_zone = r"(?:Z\b|\+00:?00|(?:UTC|GMT)\b(?![+-]))"
    seconds = r"(?::\d\d(?:\.\d+)?)?\s*\(?"
    patterns = [
        rf"{moment:%Y-%m-%d}[T ]{moment:%H:%M}{seconds}{zone}"
        for moment, zone in ((local, local_zone), (utc, utc_zone))
    ]
    assert any(re.search(p, output) for p in patterns), output


def test_show_prints_when_status_and_each_agents_whole_result_and_error(
    project: _Project, local_zone: None
) -> None:
    run = _invoke(project, "mixed", "marker-input")
    record = _record(project, run)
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

    _invoke(project, "top")
    clean = _cli("artifacts", "show", "top")
    assert clean.exit_code == 0, clean.output
    assert re.search(r"\bcompleted\b", clean.output), clean.output
    assert "completed_with_errors" not in clean.output

    fan = _record(project, _invoke(project, "fan"))
    assert fan["results"]["gated"]["status"] == "skipped", fan["results"]
    assert len(fan["results"]["fanned"]["response"]) == 2, fan["results"]
    shown = _cli("artifacts", "show", "fan")
    assert shown.exit_code == 0, f"{shown.output}{shown.exception!r}"
    assert re.search(r"gated\b.*?\bskipped\b", shown.output, re.DOTALL), shown.output
    assert shown.output.count("fanned<") >= 2, shown.output
    for item in ("alpha-item", "beta-item"):
        # once from the agent that listed it, once from the one fanned over it
        assert shown.output.count(item) >= 2, shown.output


def test_show_prints_the_runs_the_streamed_path_saves(
    project: _Project, local_zone: None
) -> None:
    saved = _invoke_streamed(project, "mixed")

    for run in saved:
        record = _record(project, run)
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


# What is not there, and names that lead out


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


# Tools and routes from one table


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
    project: _Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _Project(tmp_path / "other")
    shutil.copytree(project.root / ".llm-orc", other.root / ".llm-orc")
    with monkeypatch.context() as patched:
        patched.chdir(other.root)
        elsewhere = _invoke(other, "top", "input-elsewhere")
    first = _invoke(project, "grp/nested", "input-first")
    second = _invoke(project, "grp/nested", "input-second")

    with _client() as client:
        mcp = _Mcp(client)
        assert _rows(_answer(mcp, "list_artifacts", {})) == _get(client)
        offered = _answer(mcp, "list_artifact_runs", {"ensemble_name": "grp/nested"})
        assert _rows(offered) == _get(client, "grp/nested")
        read = _answer(mcp, "read_artifact", {"artifact_id": first})
        assert read == _get(client, first)
        assert "input-first" in json.dumps(read["agents"])
        analyzed = client.post(f"/api/artifacts/{first}/analyze")
        assert analyzed.status_code == 200, analyzed.text
        assert _answer(mcp, "analyze_execution", {"artifact_id": first}) == (
            analyzed.json()
        )
        unconfirmed = mcp.call("delete_artifact", {"artifact_id": second})
        assert unconfirmed.get("isError") is True, unconfirmed
        assert sorted(project.records()) == [first, second]
        over_rest = client.delete(f"/api/artifacts/{first}")
        over_mcp = _answer(
            mcp, "delete_artifact", {"artifact_id": second, "confirm": True}
        )

        assert over_rest.status_code == 200, over_rest.text
        assert over_rest.json() == {"deleted": True, "artifact_id": first}
        assert over_mcp == {"deleted": True, "artifact_id": second}
        assert not project.records()
        assert _get(client) == []
        assert _rows(_answer(mcp, "list_artifacts", {})) == []
        assert json.loads(_cli("artifacts", "list", "--format", "json").output) == []

        _answer(mcp, "set_project", {"path": str(other.root)})
        switched = _rows(_answer(mcp, "list_artifacts", {}))
        runs = _answer(mcp, "list_artifact_runs", {"ensemble_name": "top"})
        opened = _answer(mcp, "read_artifact", {"artifact_id": elsewhere})

        assert _names(switched) == ["top"]
        assert [row["artifact_id"] for row in _rows(runs)] == [elsewhere]
        assert "input-elsewhere" in json.dumps(opened["agents"])
        assert _get(client) == switched


# The terminal asks the service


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
