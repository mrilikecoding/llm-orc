"""Refused profile calls over REST, and the server faults that are not."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.web.test_api_profile_operations import (
    _NEW,
    _break_config,
    _client,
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
