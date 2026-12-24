"""What profile list, create, update and delete answer and write on REST and /mcp.

Every test goes through the served app with the real OrchestraService, and
asserts on status codes, answers and files on disk. MCP calls go through the
/mcp route, so the published schema applies to them.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

import llm_orc.web.api as web_api
from llm_orc.core.config.config_manager import resolve_global_config_dir
from llm_orc.web.server import create_app

_ACCEPT_HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / ".llm-orc" / "profiles").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / "library"))
    monkeypatch.setattr(web_api, "_orchestra_service", None)
    return tmp_path


def _client() -> TestClient:
    return TestClient(create_app(), raise_server_exceptions=False)


class _Mcp:
    """One initialized session on the app's /mcp route."""

    def __init__(self, client: TestClient) -> None:
        self._client = client
        self._headers = dict(_ACCEPT_HEADERS)
        response = self._post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "0.1"},
                },
            }
        )
        assert response.status_code == 200, response.text
        self._headers["mcp-session-id"] = response.headers["mcp-session-id"]
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _post(self, message: dict[str, Any]) -> Any:
        return self._client.post("/mcp", headers=self._headers, json=message)

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        response = self._post(
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params}
        )
        if "text/event-stream" not in response.headers.get("content-type", ""):
            return dict(response.json()["result"])
        data = next(
            line for line in response.text.splitlines() if line.startswith("data:")
        )
        return dict(json.loads(data[len("data:") :])["result"])

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._request("tools/call", {"name": tool, "arguments": arguments})

    def input_schema(self, tool: str) -> dict[str, Any]:
        tools = self._request("tools/list", {})["tools"]
        return next(dict(t["inputSchema"]) for t in tools if t["name"] == tool)

    def read_resource(self, uri: str) -> Any:
        contents = self._request("resources/read", {"uri": uri})["contents"]
        return json.loads(contents[0]["text"])


def _write_profile(
    directory: Path,
    name: str,
    *,
    filename: str | None = None,
    provider: str = "llama-server",
    model: str = "m",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{filename or name}.yaml"
    target.write_text(f"name: {name}\nprovider: {provider}\nmodel: {model}\n")
    return target


def _write_config_profile(project: Path, name: str, provider: str) -> Path:
    config = project / ".llm-orc" / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {"model_profiles": {name: {"provider": provider, "model": "cfg-model"}}}
        )
    )
    return config


def _profile_files(project: Path) -> dict[str, bytes]:
    """Every file a profile call could write, by path."""
    global_dir = resolve_global_config_dir()
    paths = [
        *(project / ".llm-orc").rglob("*.yaml"),
        *(global_dir / "profiles").rglob("*.yaml"),
        global_dir / "config.yaml",
    ]
    return {str(p): p.read_bytes() for p in paths if p.is_file()}


def _by_name(rows: list[dict[str, Any]]) -> dict[str, tuple[str, str, Path]]:
    names = [row["name"] for row in rows]
    assert len(names) == len(set(names)), sorted(names)
    return {
        row["name"]: (row["provider"], row["model"], Path(row["path"]).resolve())
        for row in rows
    }


def test_every_door_lists_the_profiles_a_run_uses_with_their_paths(
    project: Path,
) -> None:
    global_profiles = resolve_global_config_dir() / "profiles"
    local_profiles = project / ".llm-orc" / "profiles"
    _write_profile(global_profiles, "shared", provider="anthropic-api", model="g")
    shared = _write_profile(local_profiles, "shared", model="p")
    from_file = _write_profile(local_profiles, "from-file")
    config = _write_config_profile(project, "only-in-config", "anthropic-api")

    with _client() as client:
        # Written once the service is up: starting it copies the library's
        # profiles into the global tier, where a run can use them.
        _write_profile(project / "library" / "profiles", "library-only")
        mcp = _Mcp(client)
        rest = client.get("/api/profiles")
        tool = mcp.call("list_profiles", {})
        resource = mcp.read_resource("llm-orc://profiles")

    assert rest.status_code == 200, rest.text
    rest_rows = _by_name(rest.json())
    assert _by_name(tool["structuredContent"]["profiles"]) == rest_rows
    assert isinstance(resource, list), resource
    assert _by_name(resource) == rest_rows
    assert rest_rows["shared"] == ("llama-server", "p", shared.resolve())
    assert rest_rows["from-file"][2] == from_file.resolve()
    assert rest_rows["only-in-config"] == (
        "anthropic-api",
        "cfg-model",
        config.resolve(),
    )
    assert "library-only" not in rest_rows


def test_provider_filters_the_list_on_both_doors(project: Path) -> None:
    local_profiles = project / ".llm-orc" / "profiles"
    _write_profile(local_profiles, "wanted-file", provider="test-provider")
    _write_profile(local_profiles, "other-file", provider="llama-server")
    _write_config_profile(project, "wanted-config", "test-provider")

    with _client() as client:
        rest = client.get("/api/profiles", params={"provider": "test-provider"})
        tool = _Mcp(client).call("list_profiles", {"provider": "test-provider"})

    expected = {"wanted-file", "wanted-config"}
    assert {row["name"] for row in rest.json()} == expected
    assert {row["name"] for row in tool["structuredContent"]["profiles"]} == expected


_NEW = {"name": "fresh", "provider": "llama-server", "model": "m"}


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        pytest.param(
            "POST", "/api/profiles", {**_NEW, "scpoe": "global"}, id="create-typo"
        ),
        pytest.param(
            "PUT",
            "/api/profiles/p",
            {"model": "changed", "scpoe": "global"},
            id="update-typo",
        ),
        pytest.param("DELETE", "/api/profiles/p?scpoe=global", None, id="delete-typo"),
        pytest.param(
            "POST", "/api/profiles?scope=global", _NEW, id="create-scope-in-query"
        ),
        pytest.param(
            "PUT",
            "/api/profiles/p?scope=global",
            {"model": "changed"},
            id="update-scope-in-query",
        ),
        pytest.param(
            "DELETE",
            "/api/profiles/p",
            {"scope": "global"},
            id="delete-scope-in-body",
        ),
        pytest.param(
            "MCP", "create_profile", {**_NEW, "scpoe": "global"}, id="mcp-create-typo"
        ),
        pytest.param(
            "MCP",
            "update_profile",
            {"name": "p", "changes": {"model": "changed"}, "scpoe": "global"},
            id="mcp-update-typo",
        ),
        pytest.param(
            "MCP",
            "delete_profile",
            {"name": "p", "confirm": True, "scpoe": "global"},
            id="mcp-delete-typo",
        ),
        pytest.param("GET", "/api/profiles?provder=x", None, id="list-typo"),
        pytest.param("MCP", "list_profiles", {"provder": "x"}, id="mcp-list-typo"),
        pytest.param(
            "DELETE", "/api/profiles/p?confirm=false", None, id="delete-confirm"
        ),
        pytest.param(
            "PUT",
            "/api/profiles/p",
            {"model": "changed", "name": "q"},
            id="update-name-in-body",
        ),
    ],
)
def test_a_field_unknown_or_in_the_wrong_place_is_refused_and_changes_nothing(
    method: str, url: str, body: dict[str, Any] | None, project: Path
) -> None:
    _write_profile(project / ".llm-orc" / "profiles", "p", model="project")
    _write_profile(resolve_global_config_dir() / "profiles", "p", model="global")

    with _client() as client:
        mcp = _Mcp(client)
        before = _profile_files(project)
        if method == "MCP":
            assert body is not None
            result = mcp.call(url, body)
            assert result.get("isError") is True, result
        else:
            response = client.request(method, url, json=body)
            assert response.status_code == 422, response.text

    assert _profile_files(project) == before


def test_mcp_changes_stays_open_but_checks_the_type_of_a_setting(
    project: Path,
) -> None:
    target = _write_profile(project / ".llm-orc" / "profiles", "p")

    with _client() as client:
        mcp = _Mcp(client)
        accepted = mcp.call(
            "update_profile",
            {"name": "p", "changes": {"cost_per_token": 0.25, "system_prompt": None}},
        )
        written = target.read_text()
        refused = [
            mcp.call("update_profile", {"name": "p", "changes": changes})
            for changes in ({"max_tokens": "lots"}, {"timeout_seconds": "soon"})
        ]

    assert accepted.get("isError") is not True, accepted
    data = yaml.safe_load(written)
    assert data["cost_per_token"] == 0.25
    assert "system_prompt" in data
    assert data["system_prompt"] is None
    assert [r.get("isError") for r in refused] == [True, True], refused
    assert target.read_text() == written


@pytest.mark.parametrize(
    "confirmation",
    [
        pytest.param({}, id="not-sent"),
        pytest.param({"confirm": False}, id="false"),
    ],
)
def test_mcp_delete_needs_confirm(confirmation: dict[str, Any], project: Path) -> None:
    target = _write_profile(project / ".llm-orc" / "profiles", "p")

    with _client() as client:
        result = _Mcp(client).call("delete_profile", {"name": "p", **confirmation})

    assert result.get("isError") is True, result
    assert target.is_file()


def test_a_null_over_rest_changes_nothing(project: Path) -> None:
    target = _write_profile(project / ".llm-orc" / "profiles", "p")
    target.write_text(target.read_text() + "system_prompt: keep me\n")

    with _client() as client:
        response = client.put(
            "/api/profiles/p", json={"model": None, "system_prompt": None}
        )

    assert response.status_code == 200, response.text
    data = yaml.safe_load(target.read_text())
    assert (data["model"], data["system_prompt"]) == ("m", "keep me")


def _break_config(project: Path) -> None:
    (project / ".llm-orc" / "config.yaml").write_text("model_profiles: [unclosed\n")


def test_a_broken_config_fails_the_list_and_does_not_empty_it(project: Path) -> None:
    _write_profile(project / ".llm-orc" / "profiles", "p")

    with _client() as client:
        _break_config(project)
        rest = client.get("/api/profiles")
        tool = _Mcp(client).call("list_profiles", {})

    assert rest.status_code == 500, rest.text
    assert tool.get("isError") is True, tool


def _value_for(setting: str, schema: dict[str, Any], seed: int) -> Any:
    """A value of the declared type, different for each setting and seed."""
    options = schema.get("anyOf", [schema])
    declared = next(o for o in options if o.get("type") != "null")
    if "enum" in declared:
        return declared["enum"][seed % len(declared["enum"])]
    values: dict[str, Any] = {
        "string": f"{setting}-{seed}",
        "integer": 100 + seed,
        "number": round(seed / 100, 2),
        "boolean": True,
        "array": [f"{setting}-{seed}"],
        "object": {setting: seed},
    }
    return values[declared["type"]]


def test_every_declared_setting_reaches_the_file_from_both_doors(
    project: Path,
) -> None:
    local_profiles = project / ".llm-orc" / "profiles"

    def on_disk(name: str, keys: dict[str, Any]) -> dict[str, Any]:
        data = yaml.safe_load((local_profiles / f"{name}.yaml").read_text())
        return {key: data.get(key) for key in keys}

    with _client() as client:
        mcp = _Mcp(client)
        properties = mcp.input_schema("create_profile")["properties"]
        settings = {k: v for k, v in properties.items() if k not in ("name", "scope")}
        assert {"temperature", "max_tokens"} <= set(settings)
        first = {
            k: _value_for(k, v, seed) for seed, (k, v) in enumerate(settings.items(), 1)
        }
        second = {
            k: _value_for(k, v, seed)
            for seed, (k, v) in enumerate(settings.items(), 51)
        }
        update_schema = json.dumps(mcp.input_schema("update_profile"))

        rest_created = client.post("/api/profiles", json={"name": "by-rest", **first})
        assert rest_created.status_code == 200, rest_created.text
        assert on_disk("by-rest", first) == first

        rest_updated = client.put("/api/profiles/by-rest", json=second)
        assert rest_updated.status_code == 200, rest_updated.text
        assert on_disk("by-rest", second) == second

        mcp_created = mcp.call("create_profile", {"name": "by-mcp", **first})
        assert mcp_created.get("isError") is not True, mcp_created
        assert on_disk("by-mcp", first) == first

        mcp_updated = mcp.call("update_profile", {"name": "by-mcp", "changes": second})
        assert mcp_updated.get("isError") is not True, mcp_updated
        assert on_disk("by-mcp", second) == second

    assert [k for k in settings if f'"{k}"' not in update_schema] == []


def test_create_omits_empty_values_and_keeps_a_zero_temperature(
    project: Path,
) -> None:
    body = {**_NEW, "system_prompt": "", "timeout_seconds": 0, "temperature": 0}

    with _client() as client:
        created = client.post("/api/profiles", json=body)

    assert created.status_code == 200, created.text
    target = project / ".llm-orc" / "profiles" / "fresh.yaml"
    assert yaml.safe_load(target.read_text()) == {**_NEW, "temperature": 0}


@dataclass(frozen=True)
class _Refusal:
    method: str
    url: str
    status: int
    body: dict[str, Any] | None = None
    message: str = ""
    setup: str = ""


def _arrange(setup: str, project: Path) -> None:
    local_profiles = project / ".llm-orc" / "profiles"
    _write_profile(local_profiles, "p")
    _write_profile(resolve_global_config_dir() / "profiles", "only-global")
    _write_config_profile(project, "in-config", "llama-server")
    if setup == "no-project":
        shutil.rmtree(project / ".llm-orc")
    elif setup == "other-file-name":
        _write_profile(local_profiles, "b", filename="file-a")
    elif setup == "not-utf8":
        (local_profiles / "p.yaml").write_bytes(b"name: p\nmodel: \xff\xfe\n")
    elif setup == "not-yaml":
        (local_profiles / "p.yaml").write_text("name: [unclosed\n")
    elif setup == "impossible-date":
        (local_profiles / "p.yaml").write_text("name: p\nx: 2026-13-45\n")
    elif setup == "a-list":
        (local_profiles / "p.yaml").write_text("- name: p\n")


_CHANGE = {"model": "changed"}
_REFUSALS = {
    "duplicate": _Refusal(
        "POST", "/api/profiles", 400, {**_NEW, "name": "p"}, "already exists"
    ),
    "empty-name": _Refusal(
        "POST", "/api/profiles", 400, {**_NEW, "name": ""}, "name is required"
    ),
    "directory-in-name": _Refusal(
        "POST",
        "/api/profiles",
        400,
        {**_NEW, "name": "a/b"},
        "cannot contain a directory",
    ),
    "wrong-scope-update": _Refusal(
        "PUT", "/api/profiles/only-global", 400, _CHANGE, "global tier"
    ),
    "wrong-scope-delete": _Refusal(
        "DELETE", "/api/profiles/only-global", 400, message="global tier"
    ),
    "no-project-directory": _Refusal(
        "POST", "/api/profiles", 400, _NEW, "No project", "no-project"
    ),
    "nowhere-update": _Refusal("PUT", "/api/profiles/ghost", 404, _CHANGE, "not found"),
    "nowhere-delete": _Refusal(
        "DELETE", "/api/profiles/ghost", 404, message="not found"
    ),
    "in-config-update": _Refusal(
        "PUT", "/api/profiles/in-config", 400, _CHANGE, "config.yaml"
    ),
    "in-config-delete": _Refusal(
        "DELETE", "/api/profiles/in-config", 400, message="config.yaml"
    ),
    "in-another-file-update": _Refusal(
        "PUT", "/api/profiles/b", 400, _CHANGE, "file-a.yaml", "other-file-name"
    ),
    "in-another-file-delete": _Refusal(
        "DELETE",
        "/api/profiles/b",
        400,
        message="file-a.yaml",
        setup="other-file-name",
    ),
    "missing-field": _Refusal(
        "POST", "/api/profiles", 422, {"name": "fresh", "provider": "x"}
    ),
    "wrong-type": _Refusal("PUT", "/api/profiles/p", 422, {"temperature": "hot"}),
    "wrong-type-on-create": _Refusal(
        "POST", "/api/profiles", 422, {**_NEW, "temperature": "hot"}
    ),
    "file-not-utf8": _Refusal("PUT", "/api/profiles/p", 500, _CHANGE, setup="not-utf8"),
    "file-not-yaml": _Refusal("PUT", "/api/profiles/p", 500, _CHANGE, setup="not-yaml"),
    "file-impossible-date": _Refusal(
        "PUT", "/api/profiles/p", 500, _CHANGE, setup="impossible-date"
    ),
    "file-a-list": _Refusal("PUT", "/api/profiles/p", 500, _CHANGE, setup="a-list"),
    "nowhere-broken-config": _Refusal(
        "PUT", "/api/profiles/ghost", 500, _CHANGE, setup="broken-config"
    ),
}


@pytest.mark.parametrize("case", _REFUSALS.values(), ids=_REFUSALS.keys())
def test_a_refused_rest_call_answers_its_status_and_changes_nothing(
    case: _Refusal, project: Path
) -> None:
    _arrange(case.setup, project)

    with _client() as client:
        client.get("/health")
        if case.setup == "broken-config":
            _break_config(project)
        before = _profile_files(project)
        response = client.request(case.method, case.url, json=case.body)

    assert response.status_code == case.status, response.text
    if case.status in (400, 404):
        assert case.message in response.json()["error"]
    assert _profile_files(project) == before


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        pytest.param("update_profile", {"changes": _CHANGE}, id="update"),
        pytest.param("delete_profile", {"confirm": True}, id="delete"),
    ],
)
def test_mcp_names_the_file_of_a_listed_profile_it_cannot_change(
    tool: str, arguments: dict[str, Any], project: Path
) -> None:
    config = _write_config_profile(project, "in-config", "llama-server")
    before = config.read_bytes()

    with _client() as client:
        result = _Mcp(client).call(tool, {"name": "in-config", **arguments})

    assert result.get("isError") is True, result
    assert "config.yaml" in result["content"][0]["text"]
    assert config.read_bytes() == before
