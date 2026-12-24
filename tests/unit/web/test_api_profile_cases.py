"""The profile calls' input classes that the operation tests leave out."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field, field_validator

from llm_orc.core.config.config_manager import resolve_global_config_dir
from llm_orc.mcp.operation_tools import OperationMCP
from llm_orc.services.operations import Operation
from llm_orc.services.orchestra_service import OrchestraService
from llm_orc.services.profile_operations import ProfileChanges, UpdateProfileInput
from llm_orc.web.api.operation_routes import Route, add_operation_routes
from tests.unit.web.test_api_profile_operations import (
    _NEW,
    _break_config,
    _client,
    _Mcp,
    _profile_files,
    _write_config_profile,
    _write_profile,
    project,
)

__all__ = ["project"]

_CHANGE = {"model": "changed"}


@pytest.mark.parametrize(
    ("method", "url", "body", "message"),
    [
        pytest.param(
            "POST",
            "/api/profiles",
            {**_NEW, "name": "a\\b"},
            "cannot contain a directory",
            id="create-backslash",
        ),
        pytest.param(
            "POST",
            "/api/profiles",
            {**_NEW, "name": "n" * 300},
            "cannot take it",
            id="create-too-long",
        ),
        pytest.param(
            "PUT",
            "/api/profiles/" + "n" * 300,
            _CHANGE,
            "cannot take it",
            id="update-too-long",
        ),
        pytest.param(
            "DELETE",
            "/api/profiles/a%5Cb",
            None,
            "cannot contain a directory",
            id="delete-backslash",
        ),
        pytest.param(
            "POST",
            "/api/profiles",
            {**_NEW, "name": "linked"},
            "resolves outside",
            id="create-symlinked",
        ),
        pytest.param(
            "PUT", "/api/profiles/linked", _CHANGE, "resolves outside", id="symlinked"
        ),
        pytest.param(
            "DELETE",
            "/api/profiles/own",
            None,
            "own.local.yaml",
            id="delete-only-an-override",
        ),
    ],
)
def test_a_name_the_caller_cannot_use_is_a_400(
    method: str,
    url: str,
    body: dict[str, Any] | None,
    message: str,
    project: Path,
) -> None:
    profiles = project / ".llm-orc" / "profiles"
    outside = _write_profile(project / "elsewhere", "linked")
    (profiles / "linked.yaml").symlink_to(outside)
    _write_profile(profiles, "own", filename="own.local")

    with _client() as client:
        before = _profile_files(project)
        response = client.request(method, url, json=body)

    assert response.status_code == 400, response.text
    assert message in response.json()["error"]
    assert _profile_files(project) == before


def _impossible_date_config(project: Path) -> None:
    (project / ".llm-orc" / "config.yaml").write_text("x: 2026-13-45\n")


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_break_config, id="not-yaml"),
        pytest.param(_impossible_date_config, id="impossible-date"),
    ],
)
@pytest.mark.parametrize(
    ("method", "body"), [("PUT", _CHANGE), ("DELETE", None)], ids=["update", "delete"]
)
def test_a_broken_config_behind_an_unknown_name_is_a_500(
    method: str,
    body: dict[str, Any] | None,
    damage: Any,
    project: Path,
) -> None:
    _write_config_profile(project, "in-config", "llama-server")

    with _client() as client:
        damage(project)
        response = client.request(method, "/api/profiles/ghost", json=body)

    assert response.status_code == 500, response.text


def _stored(directory: Path, name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((directory / f"{name}.yaml").read_text()))


@pytest.mark.parametrize(
    ("sent", "written"),
    [
        pytest.param({}, {}, id="absent"),
        pytest.param(
            {
                "system_prompt": None,
                "timeout_seconds": None,
                "temperature": None,
                "max_tokens": None,
            },
            {},
            id="null",
        ),
        pytest.param({"max_tokens": 0}, {"max_tokens": 0}, id="zero-max-tokens"),
    ],
)
def test_what_create_writes_for_an_unset_setting(
    sent: dict[str, Any], written: dict[str, Any], project: Path
) -> None:
    with _client() as client:
        response = client.post("/api/profiles", json={**_NEW, **sent})

    assert response.status_code == 200, response.text
    assert _stored(project / ".llm-orc" / "profiles", "fresh") == {**_NEW, **written}


@pytest.mark.parametrize(
    ("changes", "written"),
    [
        pytest.param({}, {}, id="empty-body"),
        pytest.param(
            {"system_prompt": "", "timeout_seconds": 0},
            {"system_prompt": "", "timeout_seconds": 0},
            id="empty-and-zero",
        ),
        pytest.param(
            {"temperature": 0, "max_tokens": 0},
            {"temperature": 0, "max_tokens": 0},
            id="zero",
        ),
    ],
)
def test_what_update_writes_over_rest(
    changes: dict[str, Any], written: dict[str, Any], project: Path
) -> None:
    profiles = project / ".llm-orc" / "profiles"
    _write_profile(profiles, "fresh")

    with _client() as client:
        response = client.put("/api/profiles/fresh", json=changes)

    assert response.status_code == 200, response.text
    assert _stored(profiles, "fresh") == {**_NEW, **written}


def test_the_global_scope_writes_to_the_global_directory(project: Path) -> None:
    with _client() as client:
        response = client.post("/api/profiles", json={**_NEW, "scope": "global"})

    assert response.status_code == 200, response.text
    assert _stored(resolve_global_config_dir() / "profiles", "fresh") == _NEW
    assert not (project / ".llm-orc" / "profiles" / "fresh.yaml").exists()


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        pytest.param("POST", "/api/profiles", {**_NEW, "scope": "x"}, id="create"),
        pytest.param("PUT", "/api/profiles/p", {"scope": "x"}, id="update"),
        pytest.param("DELETE", "/api/profiles/p?scope=x", None, id="delete"),
    ],
)
def test_an_invalid_scope_is_a_422(
    method: str, url: str, body: dict[str, Any] | None, project: Path
) -> None:
    _write_profile(project / ".llm-orc" / "profiles", "p")

    with _client() as client:
        before = _profile_files(project)
        response = client.request(method, url, json=body)

    assert response.status_code == 422, response.text
    assert _profile_files(project) == before


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        pytest.param("DELETE", "/api/profiles/p?confirm=true", None, id="confirm"),
        pytest.param("PUT", "/api/profiles/p?name=q", _CHANGE, id="name-in-query"),
        pytest.param("DELETE", "/api/profiles/p", {}, id="delete-body"),
        pytest.param("GET", "/api/profiles", {"provider": "x"}, id="list-body"),
    ],
)
def test_nothing_is_taken_where_the_route_does_not_take_it(
    method: str, url: str, body: dict[str, Any] | None, project: Path
) -> None:
    _write_profile(project / ".llm-orc" / "profiles", "p")

    with _client() as client:
        before = _profile_files(project)
        response = client.request(method, url, json=body)

    assert response.status_code == 422, response.text
    assert _profile_files(project) == before


def test_a_number_sent_as_text_is_written_as_a_number(project: Path) -> None:
    profiles = project / ".llm-orc" / "profiles"
    _write_profile(profiles, "p")

    with _client() as client:
        rest = client.put("/api/profiles/p", json={"max_tokens": "7"})
        tool = _Mcp(client).call(
            "update_profile", {"name": "p", "changes": {"timeout_seconds": "5"}}
        )

    assert rest.status_code == 200, rest.text
    assert tool.get("isError") is not True, tool
    stored = _stored(profiles, "p")
    assert (stored["max_tokens"], stored["timeout_seconds"]) == (7, 5)


@pytest.mark.parametrize("field", list(UpdateProfileInput.model_fields))
def test_mcp_changes_refuse_the_operations_own_fields(
    field: str, project: Path
) -> None:
    _write_profile(project / ".llm-orc" / "profiles", "p")

    with _client() as client:
        before = _profile_files(project)
        result = _Mcp(client).call(
            "update_profile", {"name": "p", "changes": {field: "global"}}
        )

    assert result.get("isError") is True, result
    message = result["content"][0]["text"]
    assert f"beside changes, not inside it: {field}" in message
    assert _profile_files(project) == before


def test_a_refused_argument_is_named(project: Path) -> None:
    with _client() as client:
        result = _Mcp(client).call("list_profiles", {"provder": "x"})

    assert result.get("isError") is True, result
    assert "provder" in result["content"][0]["text"]


def test_a_tool_outside_the_table_still_ignores_an_unknown_argument(
    project: Path,
) -> None:
    with _client() as client:
        result = _Mcp(client).call("list_scripts", {"provder": "x"})

    assert result.get("isError") is not True, result


def _both_doors(
    input_model: type[BaseModel], routes: list[Route]
) -> tuple[TestClient, OperationMCP, list[dict[str, Any]]]:
    """One made-up operation on both doors, with what reached its handler."""
    written: list[dict[str, Any]] = []

    async def write(_: OrchestraService, arguments: dict[str, Any]) -> dict[str, Any]:
        written.append(arguments)
        return {}

    operation = Operation("write_thing", "Write a thing.", input_model, write)
    service = cast(OrchestraService, None)
    router = APIRouter()
    add_operation_routes(router, [operation], routes, lambda: service)
    app = FastAPI()
    app.include_router(router)
    mcp = OperationMCP("things")
    mcp.add_operation(operation, lambda: service)
    return TestClient(app, raise_server_exceptions=False), mcp, written


class _Ruled(BaseModel):
    name: str
    level: int = 0
    size: int = Field(1, le=5)

    @field_validator("level")
    @classmethod
    def _not_negative(cls, level: int) -> int:
        if level < 0:
            raise ValueError("level cannot be negative")
        return level


@pytest.mark.parametrize(
    ("method", "broken"),
    [
        pytest.param("POST", {"level": -1}, id="validator-in-body"),
        pytest.param("DELETE", {"level": -1}, id="validator-in-query"),
        pytest.param("POST", {"size": 9}, id="range-in-body"),
        pytest.param("DELETE", {"size": 9}, id="range-in-query"),
    ],
)
async def test_a_rule_on_the_declaration_holds_on_both_doors(
    method: str, broken: dict[str, int]
) -> None:
    client, mcp, written = _both_doors(
        _Ruled,
        [
            Route("POST", "/things", "write_thing"),
            Route("DELETE", "/things/{name}", "write_thing"),
        ],
    )

    if method == "POST":
        response = client.post("/things", json={"name": "a", **broken})
    else:
        response = client.delete("/things/a", params=broken)
    with pytest.raises(ToolError, match=next(iter(broken))):
        await mcp.call_tool("write_thing", {"name": "a", **broken})

    assert response.status_code == 422, response.text
    assert written == []


class _ChangesWithADefault(ProfileChanges):
    mode: str = "fast"


class _UpdateWithADefault(BaseModel):
    name: str
    changes: _ChangesWithADefault


async def test_an_update_leaves_a_setting_with_a_default_alone() -> None:
    client, mcp, written = _both_doors(
        _UpdateWithADefault,
        [Route("PUT", "/things/{name}", "write_thing", flatten="changes")],
    )

    response = client.put("/things/a", json=_CHANGE)
    await mcp.call_tool("write_thing", {"name": "a", "changes": _CHANGE})

    assert response.status_code == 200, response.text
    assert [arguments["changes"] for arguments in written] == [_CHANGE, _CHANGE]


def test_the_published_changes_name_no_default(project: Path) -> None:
    with _client() as client:
        schema = _Mcp(client).input_schema("update_profile")

    settings = schema["$defs"]["ProfileChanges"]["properties"]
    assert {"model", "temperature", "max_tokens"} <= set(settings)
    assert [name for name, setting in settings.items() if "default" in setting] == []
