"""Tests for the scripts API endpoints."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import llm_orc.web.api

_SERVICE = "llm_orc.web.api._orchestra_service"


class TestScriptsAPI:
    """Tests for /api/scripts endpoints."""

    def test_list_scripts_returns_result(self, client: TestClient) -> None:
        """GET /api/scripts returns the service's result."""
        service = MagicMock()
        service.list_scripts = AsyncMock(return_value={"scripts": []})

        with patch(_SERVICE, service):
            response = client.get("/api/scripts")

        assert response.status_code == 200
        assert response.json() == {"scripts": []}

    def test_get_script_returns_detail(self, client: TestClient) -> None:
        """GET /api/scripts/{name} passes the whole name."""
        service = MagicMock()
        service.get_script = AsyncMock(return_value={"name": "a/b.py"})

        with patch(_SERVICE, service):
            response = client.get("/api/scripts/a%2Fb.py")

        assert response.status_code == 200
        service.get_script.assert_awaited_once_with({"name": "a/b.py"})

    def test_test_script_returns_result(self, client: TestClient) -> None:
        """POST /api/scripts/{name}/test passes the name and the input."""
        service = MagicMock()
        service.test_script = AsyncMock(return_value={"success": True})

        with patch(_SERVICE, service):
            response = client.post(
                "/api/scripts/a%2Fb.py/test", json={"input": '{"value": 42}'}
            )

        assert response.status_code == 200
        service.test_script.assert_awaited_once_with(
            {"name": "a/b.py", "input": '{"value": 42}', "parameters": None}
        )


class TestScriptNamesOverRest:
    """The name is the whole path, its slashes encoded or not."""

    @pytest.fixture
    def scripts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        folder = tmp_path / ".llm-orc" / "scripts" / "test"
        folder.mkdir(parents=True)
        (folder / "test.py").write_text("print('ran')\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(llm_orc.web.api, "_orchestra_service", None)
        return folder

    @pytest.mark.parametrize("url", ["test%2Ftest.py", "test/test.py"])
    def test_opens_and_tests(self, client: TestClient, scripts: Path, url: str) -> None:
        opened = client.get(f"/api/scripts/{url}")
        tested = client.post(f"/api/scripts/{url}/test", json={})

        assert opened.json()["path"] == str(scripts / "test.py")
        assert tested.json()["stdout"] == "ran\n"

    def test_a_trailing_slash_is_a_bad_name(
        self, client: TestClient, scripts: Path
    ) -> None:
        response = client.get("/api/scripts/test/test.py/")

        assert response.status_code == 400, response.text

    def test_parameters_that_are_not_an_object_are_refused(
        self, client: TestClient, scripts: Path
    ) -> None:
        response = client.post(
            "/api/scripts/test/test.py/test", json={"parameters": [1]}
        )

        assert response.status_code == 422, response.text
