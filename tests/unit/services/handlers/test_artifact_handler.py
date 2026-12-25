"""Unit tests for how ArtifactHandler reads saved runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.services.handlers.artifact_handler import ArtifactHandler


@pytest.fixture
def mock_config_manager() -> Any:
    config = MagicMock()
    config.global_config_dir = "/fake/.llm-orc"
    config.local_config_dir = None
    return config


@pytest.fixture
def handler(mock_config_manager: Any) -> ArtifactHandler:
    return ArtifactHandler(config_manager=mock_config_manager)


def _analyzing(artifact: dict[str, Any]) -> ArtifactHandler:
    handler = ArtifactHandler()
    handler.read_artifact = AsyncMock(return_value=artifact)  # type: ignore[method-assign]
    return handler


# ---------------------------------------------------------------------------


class TestReadArtifact:
    """read_artifact reads execution.json or raises."""

    async def test_returns_parsed_json(
        self, handler: ArtifactHandler, tmp_path: Path
    ) -> None:
        """Existing execution.json is parsed and returned."""
        artifact_dir = tmp_path / "my-ens" / "20240101T000000"
        artifact_dir.mkdir(parents=True)
        payload: dict[str, Any] = {"status": "success", "results": {}}
        (artifact_dir / "execution.json").write_text(json.dumps(payload))

        handler.get_artifacts_dir = MagicMock(return_value=tmp_path)  # type: ignore[method-assign]
        result = await handler.read_artifact("my-ens", "20240101T000000")
        assert result["status"] == "success"

    async def test_raises_when_execution_json_missing(
        self, handler: ArtifactHandler, tmp_path: Path
    ) -> None:
        """Missing execution.json raises ValueError."""
        handler.get_artifacts_dir = MagicMock(return_value=tmp_path)  # type: ignore[method-assign]

        with pytest.raises(ValueError, match="Artifact not found"):
            await handler.read_artifact("ens", "no-such-id")


# ---------------------------------------------------------------------------
# get_artifacts_dir
# ---------------------------------------------------------------------------


class TestGetArtifactsDir:
    """get_artifacts_dir resolves the correct artifacts directory."""

    def test_returns_global_config_dir_when_named_artifacts_and_exists(
        self, handler: ArtifactHandler, tmp_path: Path, mock_config_manager: Any
    ) -> None:
        """If global_config_dir is itself named 'artifacts' and exists, return it."""
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()
        mock_config_manager.global_config_dir = str(artifacts_dir)

        result = handler.get_artifacts_dir()

        assert result == artifacts_dir

    def test_returns_project_artifacts_when_project_has_local_dir(
        self, handler: ArtifactHandler, tmp_path: Path, mock_config_manager: Any
    ) -> None:
        """A project's .llm-orc/artifacts is returned, whatever cwd is."""
        local_dir = tmp_path / ".llm-orc"
        (local_dir / "artifacts").mkdir(parents=True)
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        mock_config_manager.local_config_dir = local_dir

        result = handler.get_artifacts_dir()

        assert result == local_dir / "artifacts"

    def test_state_override_wins_over_the_project(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """LLM_ORC_STATE_DIR beats the project's .llm-orc."""
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        mock_config_manager.local_config_dir = tmp_path / ".llm-orc"
        monkeypatch.setenv("LLM_ORC_STATE_DIR", str(tmp_path / "state"))

        result = handler.get_artifacts_dir()

        assert result == tmp_path / "state" / "artifacts"

    def test_falls_back_to_the_state_dir_when_no_project(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With no project, <state>/artifacts, not <cwd>/.llm-orc/artifacts."""
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
        empty = tmp_path / "empty"
        empty.mkdir()
        monkeypatch.chdir(empty)

        result = handler.get_artifacts_dir()

        assert result == tmp_path / "xdg" / "llm-orc" / "artifacts"


# -------------------------------------------------------------------
# read_artifacts — lines 158-187
# -------------------------------------------------------------------


class TestReadArtifacts:
    """Tests for listing artifacts of an ensemble."""

    async def test_returns_empty_when_dir_missing(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Returns [] when the ensemble artifacts dir doesn't exist."""
        mock_config_manager.global_config_dir = str(tmp_path)
        patch_target = "llm_orc.services.handlers.artifact_handler.Path.cwd"
        with patch(patch_target, return_value=tmp_path):
            result = await handler.read_artifacts("no-such")

        assert result == []

    async def test_lists_valid_artifact(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Parses execution.json and returns artifact metadata."""
        mock_config_manager.local_config_dir = tmp_path / ".llm-orc"
        arts = tmp_path / ".llm-orc" / "artifacts" / "my-ens"
        run_dir = arts / "20240101_120000"
        run_dir.mkdir(parents=True)
        execution = {
            "metadata": {
                "started_at": "2024-01-01T12:00:00",
                "duration": 3.5,
                "agents_used": 2,
            },
            "status": "completed",
        }
        (run_dir / "execution.json").write_text(json.dumps(execution))
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        patch_target = "llm_orc.services.handlers.artifact_handler.Path.cwd"
        with patch(patch_target, return_value=tmp_path):
            result = await handler.read_artifacts("my-ens")

        assert len(result) == 1
        assert result[0]["id"] == "20240101_120000"
        assert result[0]["status"] == "completed"
        assert result[0]["duration"] == 3.5

    async def test_skips_non_dir_entries(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Non-directory entries are skipped."""
        arts = tmp_path / ".llm-orc" / "artifacts" / "my-ens"
        arts.mkdir(parents=True)
        (arts / "stray-file.txt").write_text("ignore me")
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        mock_config_manager.local_config_dir = tmp_path / ".llm-orc"
        result = await handler.read_artifacts("my-ens")

        assert result == []

    async def test_skips_dir_without_execution_json(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Dirs without execution.json are skipped."""
        arts = tmp_path / ".llm-orc" / "artifacts" / "my-ens"
        (arts / "empty-run").mkdir(parents=True)
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        mock_config_manager.local_config_dir = tmp_path / ".llm-orc"
        result = await handler.read_artifacts("my-ens")

        assert result == []

    async def test_swallows_corrupt_json(
        self,
        handler: ArtifactHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Corrupt execution.json is skipped without raising."""
        arts = tmp_path / ".llm-orc" / "artifacts" / "my-ens"
        run_dir = arts / "bad-run"
        run_dir.mkdir(parents=True)
        (run_dir / "execution.json").write_text("{invalid")
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        mock_config_manager.local_config_dir = tmp_path / ".llm-orc"
        result = await handler.read_artifacts("my-ens")

        assert result == []


class TestArtifactsDirFollowsState:
    def test_no_project_reads_the_state_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        handler = ArtifactHandler(
            config_manager=ConfigurationManager(
                project_dir=tmp_path / "noproj", provision=False
            )
        )

        expected = tmp_path / "xdg" / "llm-orc" / "artifacts"
        assert handler.get_artifacts_dir() == expected

    def test_project_reads_its_dot_dir(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc").mkdir()
        handler = ArtifactHandler(
            config_manager=ConfigurationManager(project_dir=tmp_path, provision=False)
        )
        assert handler.get_artifacts_dir() == tmp_path / ".llm-orc" / "artifacts"


class TestAnalyzeExecution:
    """Tests for analyze_execution (lines 182-197)."""

    async def test_raises_when_artifact_id_missing(self) -> None:
        """analyze_execution raises ValueError when artifact_id is absent."""
        handler = ArtifactHandler()

        with pytest.raises(ValueError, match="artifact_id is required"):
            await handler.analyze_execution({})

    async def test_raises_for_invalid_artifact_id_format(self) -> None:
        """analyze_execution raises ValueError for IDs without exactly one slash."""
        handler = ArtifactHandler()

        with pytest.raises(ValueError, match="Invalid artifact_id format"):
            await handler.analyze_execution({"artifact_id": "no-slash-here"})

    async def test_raises_for_too_many_slashes(self) -> None:
        """analyze_execution raises ValueError when ID has more than two parts."""
        handler = ArtifactHandler()

        with pytest.raises(ValueError, match="Invalid artifact_id format"):
            await handler.analyze_execution({"artifact_id": "a/b/c"})

    async def test_returns_analysis_for_all_success(self) -> None:
        """analyze_execution counts successful agents correctly."""
        artifact: dict[str, Any] = {
            "results": {
                "agent-a": {"status": "success"},
                "agent-b": {"status": "success"},
            },
            "cost": 0.05,
            "duration": 10,
        }
        handler = _analyzing(artifact)

        result = await handler.analyze_execution({"artifact_id": "my-ensemble/abc123"})

        assert result["analysis"]["total_agents"] == 2
        assert result["analysis"]["successful_agents"] == 2
        assert result["analysis"]["failed_agents"] == 0
        assert result["metrics"]["agent_success_rate"] == 1.0
        assert result["metrics"]["cost"] == 0.05
        assert result["metrics"]["duration"] == 10

    async def test_returns_analysis_with_mixed_results(self) -> None:
        """analyze_execution reports failed agents when status != success."""
        artifact: dict[str, Any] = {
            "results": {
                "agent-a": {"status": "success"},
                "agent-b": {"status": "error"},
                "agent-c": {"status": "error"},
            },
        }
        handler = _analyzing(artifact)

        result = await handler.analyze_execution({"artifact_id": "ens/run1"})

        assert result["analysis"]["total_agents"] == 3
        assert result["analysis"]["successful_agents"] == 1
        assert result["analysis"]["failed_agents"] == 2
        assert result["metrics"]["agent_success_rate"] == pytest.approx(1 / 3)

    async def test_returns_zero_rate_for_empty_results(self) -> None:
        """analyze_execution returns 0.0 success rate when results dict is empty."""
        handler = _analyzing({"results": {}})

        result = await handler.analyze_execution({"artifact_id": "ens/run1"})

        assert result["analysis"]["total_agents"] == 0
        assert result["metrics"]["agent_success_rate"] == 0.0

    async def test_defaults_cost_and_duration_to_zero(self) -> None:
        """Returns 0 for cost/duration when absent."""
        artifact: dict[str, Any] = {
            "results": {"agent-a": {"status": "success"}},
        }
        handler = _analyzing(artifact)

        result = await handler.analyze_execution({"artifact_id": "ens/run1"})

        assert result["metrics"]["cost"] == 0
        assert result["metrics"]["duration"] == 0
