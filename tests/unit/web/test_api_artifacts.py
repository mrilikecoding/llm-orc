"""Tests for the artifacts API endpoints."""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from llm_orc.services.handlers.scope import NotFoundInScopeError


class TestArtifactsAPI:
    """Tests for /api/artifacts endpoints."""

    def test_list_artifacts_returns_list(self, client: TestClient) -> None:
        """GET /api/artifacts returns all ensembles with artifacts."""
        mock_service = MagicMock()
        with patch("llm_orc.web.api._orchestra_service", mock_service):
            mock_service.list_artifacts = AsyncMock(
                return_value={"ensembles": [{"ensemble": "my-ensemble", "count": 3}]}
            )

            response = client.get("/api/artifacts")

            assert response.status_code == 200
            data = response.json()
            assert isinstance(data, list)
            assert data[0]["ensemble"] == "my-ensemble"

    def test_get_ensemble_artifacts_returns_list(self, client: TestClient) -> None:
        """GET /api/artifacts/{ensemble} returns artifacts for that ensemble."""
        mock_service = MagicMock()
        with patch("llm_orc.web.api._orchestra_service", mock_service):
            mock_service.list_artifact_runs = AsyncMock(
                return_value={"runs": [{"id": "abc123", "timestamp": "2025-01-01"}]}
            )

            response = client.get("/api/artifacts/my-ensemble")

            assert response.status_code == 200
            data = response.json()
            assert data[0]["id"] == "abc123"

    def test_get_artifact_returns_detail(self, client: TestClient) -> None:
        """A path that ends in a run's timestamp is a run."""
        mock_service = MagicMock()
        with patch("llm_orc.web.api._orchestra_service", mock_service):
            mock_service.open_artifact = AsyncMock(return_value={"id": "one"})

            response = client.get("/api/artifacts/my-ensemble/20250101-000000-000")

            assert response.status_code == 200
            assert response.json()["id"] == "one"
            mock_service.open_artifact.assert_awaited_once_with(
                "my-ensemble/20250101-000000-000"
            )

    def test_get_artifact_returns_404_when_not_found(self, client: TestClient) -> None:
        """A run that is not there is 404."""
        mock_service = MagicMock()
        with patch("llm_orc.web.api._orchestra_service", mock_service):
            mock_service.open_artifact = AsyncMock(
                side_effect=NotFoundInScopeError("Artifact not found")
            )

            response = client.get("/api/artifacts/my-ensemble/20250101-000000-000")

            assert response.status_code == 404

    def test_delete_artifact_returns_result(self, client: TestClient) -> None:
        """DELETE /api/artifacts/{ensemble}/{artifact_id} deletes the artifact."""
        mock_service = MagicMock()
        with patch("llm_orc.web.api._orchestra_service", mock_service):
            mock_service.delete_artifact = AsyncMock(
                return_value={
                    "status": "deleted",
                    "artifact_id": "my-ensemble/abc123",
                }
            )

            response = client.delete("/api/artifacts/my-ensemble/abc123")

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "deleted"

    def test_analyze_artifact_returns_result(self, client: TestClient) -> None:
        """POST /api/artifacts/{artifact_id}/analyze returns analysis."""
        mock_service = MagicMock()
        with patch("llm_orc.web.api._orchestra_service", mock_service):
            mock_service.analyze_execution = AsyncMock(
                return_value={"summary": "2 agents ran successfully"}
            )

            response = client.post("/api/artifacts/abc123/analyze")

            assert response.status_code == 200
            data = response.json()
            assert "summary" in data
