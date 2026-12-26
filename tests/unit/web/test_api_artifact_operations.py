"""The artifact table, as REST, the agents' tools and the resources reach it."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.mcp.server import MCPServer
from tests.unit.services.handlers.saved_runs import FIRST, SECOND, save
from tests.unit.web.test_api_profile_operations import _client

_RUN = f"grp/nested/{FIRST}"


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import llm_orc.web.api as web_api

    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    folder = tmp_path / "state" / "artifacts"
    save(folder, _RUN, {"status": "completed", "results": {}})
    return folder


@pytest.fixture
def server(tmp_path: Path) -> MCPServer:
    config = ConfigurationManager(project_dir=tmp_path, provision=False)
    return MCPServer(config_manager=config)


async def test_call_tool_reaches_every_artifact_operation(
    artifacts: Path, server: MCPServer
) -> None:
    listed = await server.call_tool("list_artifacts", {})
    runs = await server.call_tool("list_artifact_runs", {"ensemble_name": "grp/nested"})
    read = await server.call_tool("read_artifact", {"artifact_id": _RUN})
    analyzed = await server.call_tool("analyze_execution", {"artifact_id": _RUN})

    assert [row["name"] for row in listed["ensembles"]] == ["grp/nested"]
    assert [row["artifact_id"] for row in runs["runs"]] == [_RUN]
    assert read["artifact_id"] == _RUN
    assert analyzed["analysis"]["total_agents"] == 0


@pytest.mark.parametrize(
    ("tool", "argument"),
    [("list_artifact_runs", "ensemble_name"), ("read_artifact", "artifact_id")],
)
async def test_call_tool_with_nothing_named_is_refused(
    artifacts: Path, server: MCPServer, tool: str, argument: str
) -> None:
    with pytest.raises(ValueError, match=f"{argument} is required"):
        await server.call_tool(tool, {})


async def test_latest_and_an_encoded_name_over_the_resources(
    artifacts: Path, server: MCPServer
) -> None:
    save(artifacts, f"grp/nested/{SECOND}")

    read = await server.read_resource("llm-orc://artifact/grp%2Fnested/latest")
    rows = await server.read_resource("llm-orc://artifacts/grp%2Fnested")
    metrics = await server.read_resource("llm-orc://metrics/grp%2Fnested")

    assert read["artifact_id"] == f"grp/nested/{SECOND}"
    assert len(rows) == metrics["total_executions"] == 2


async def test_no_runs_is_empty_to_a_resource(
    artifacts: Path, server: MCPServer
) -> None:
    assert await server.read_resource("llm-orc://artifacts/never") == []
    metrics = await server.read_resource("llm-orc://metrics/never")
    assert metrics["total_executions"] == 0


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("/api/artifacts/grp/nested", 200),
        ("/api/artifacts/grp/nested/", 200),
        (f"/api/artifacts/{_RUN}", 200),
        ("/api/artifacts/grp%2Fnested", 200),
        (f"/api/artifacts/grp%2Fnested%2F{FIRST}", 200),
        ("/api/artifacts/grp/nested/latest", 400),
        (f"/api/artifacts/grp/nested/{SECOND}", 404),
        ("/api/artifacts/grp/nested/mistyped", 404),
        ("/api/artifacts/" + "x" * 300, 400),
    ],
)
def test_a_get_path_is_a_run_or_else_an_ensemble(
    artifacts: Path, url: str, status: int
) -> None:
    (artifacts / "grp" / "nested" / "latest").symlink_to(FIRST)

    with _client() as client:
        response = client.get(url)

    assert response.status_code == status, response.text


def test_analyze_takes_no_body(artifacts: Path) -> None:
    with _client() as client:
        bare = client.post(f"/api/artifacts/{_RUN}/analyze")
        empty = client.post(f"/api/artifacts/{_RUN}/analyze", json={})

    assert bare.status_code == 200, bare.text
    assert empty.status_code == 422, empty.text
