"""Tests for the scripts API endpoints."""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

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
