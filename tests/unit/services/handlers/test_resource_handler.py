"""Unit tests for ResourceHandler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.services.handlers.resource_handler import ResourceHandler


@pytest.fixture
def mock_config_manager() -> Any:
    config = MagicMock()
    config.get_ensembles_dirs.return_value = []
    config.get_model_profiles.return_value = {}
    config.global_config_dir = "/fake/.llm-orc"
    config.local_config_dir = None
    return config


@pytest.fixture
def mock_ensemble_loader() -> Any:
    return MagicMock()


@pytest.fixture
def handler(mock_config_manager: Any, mock_ensemble_loader: Any) -> ResourceHandler:
    return ResourceHandler(
        config_manager=mock_config_manager,
        ensemble_loader=mock_ensemble_loader,
    )


def _fake_agent(
    name: str = "agent-1",
    model_profile: str | None = "some-profile",
    depends_on: list[str] | None = None,
    ensemble: str | None = None,
    script: str | None = None,
    parameters: dict[str, Any] | None = None,
    input_key: str | None = None,
    fan_out: bool = False,
    when: str | None = None,
) -> Any:
    agent = MagicMock()
    agent.name = name
    agent.model_profile = model_profile
    agent.depends_on = depends_on or []
    agent.ensemble = ensemble
    agent.script = script
    agent.parameters = parameters
    agent.input_key = input_key
    agent.fan_out = fan_out
    agent.when = when
    return agent


def _fake_ensemble_config(
    name: str = "my-ensemble",
    description: str = "A test ensemble",
    agents: list[Any] | None = None,
) -> Any:
    config = MagicMock()
    config.name = name
    config.description = description
    config.agents = agents if agents is not None else []
    return config


# ---------------------------------------------------------------------------
# read_resource routing (lines 42-61)
# ---------------------------------------------------------------------------


class TestReadResourceRouting:
    """read_resource raises or delegates based on the URI."""

    async def test_invalid_scheme_raises(self, handler: ResourceHandler) -> None:
        """Non llm-orc:// URIs raise ValueError."""
        with pytest.raises(ValueError, match="Invalid URI scheme"):
            await handler.read_resource("http://ensembles")

    async def test_ensembles_delegates(self, handler: ResourceHandler) -> None:
        """llm-orc://ensembles calls read_ensembles."""
        handler.read_ensembles = AsyncMock(return_value=[])  # type: ignore[method-assign]
        result = await handler.read_resource("llm-orc://ensembles")
        handler.read_ensembles.assert_awaited_once()
        assert result == []

    async def test_ensemble_by_name_delegates(self, handler: ResourceHandler) -> None:
        """llm-orc://ensemble/<name> calls read_ensemble with the name."""
        expected: dict[str, Any] = {"name": "foo"}
        handler.read_ensemble = AsyncMock(return_value=expected)  # type: ignore[method-assign]
        result = await handler.read_resource("llm-orc://ensemble/foo")
        handler.read_ensemble.assert_awaited_once_with("foo")
        assert result == expected

    async def test_artifacts_delegates(self, handler: ResourceHandler) -> None:
        """llm-orc://artifacts/<ensemble> calls read_artifacts."""
        handler.read_artifacts = AsyncMock(return_value=[])  # type: ignore[method-assign]
        await handler.read_resource("llm-orc://artifacts/my-ensemble")
        handler.read_artifacts.assert_awaited_once_with("my-ensemble")

    async def test_artifact_by_id_delegates(self, handler: ResourceHandler) -> None:
        """llm-orc://artifact/<ensemble>/<id> calls read_artifact."""
        expected: dict[str, Any] = {"status": "success"}
        handler.read_artifact = AsyncMock(return_value=expected)  # type: ignore[method-assign]
        result = await handler.read_resource("llm-orc://artifact/ens/123")
        handler.read_artifact.assert_awaited_once_with("ens", "123")
        assert result == expected

    async def test_metrics_delegates(self, handler: ResourceHandler) -> None:
        """llm-orc://metrics/<ensemble> calls read_metrics."""
        expected: dict[str, Any] = {"total_executions": 5}
        handler.read_metrics = AsyncMock(return_value=expected)  # type: ignore[method-assign]
        result = await handler.read_resource("llm-orc://metrics/ens")
        handler.read_metrics.assert_awaited_once_with("ens")
        assert result == expected

    async def test_profiles_delegates(self, handler: ResourceHandler) -> None:
        """llm-orc://profiles calls read_profiles."""
        handler.read_profiles = AsyncMock(return_value=[])  # type: ignore[method-assign]
        await handler.read_resource("llm-orc://profiles")
        handler.read_profiles.assert_awaited_once()

    async def test_unknown_path_raises(self, handler: ResourceHandler) -> None:
        """An unrecognised path raises ValueError."""
        with pytest.raises(ValueError, match="Resource not found"):
            await handler.read_resource("llm-orc://unknown-resource")


# ---------------------------------------------------------------------------
# read_ensembles — missing directory skipped (line 74)
# ---------------------------------------------------------------------------


class TestReadEnsemblesSkipsMissingDir:
    """read_ensembles skips directories that do not exist."""

    async def test_skips_nonexistent_dir(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """Missing ensemble directory produces no entries."""
        mock_config_manager.get_ensembles_dirs.return_value = [
            "/does/not/exist/ensembles"
        ]
        result = await handler.read_ensembles()
        assert result == []

    async def test_swallows_load_error(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
        tmp_path: Path,
    ) -> None:
        """A corrupt YAML file is skipped without raising (lines 93-94)."""
        mock_config_manager.get_ensembles_dirs.return_value = [str(tmp_path)]
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("name: ok\n")

        # Make the loader raise for this file
        mock_ensemble_loader.load_from_file.side_effect = RuntimeError("parse error")

        result = await handler.read_ensembles()
        assert result == []


# ---------------------------------------------------------------------------
# determine_source (lines 110-113)
# ---------------------------------------------------------------------------


class TestDetermineSource:
    """determine_source returns the correct source label."""

    def test_local_when_dot_llm_orc_without_library(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """A directory classified 'local' is 'local'."""
        mock_config_manager.classify_tier = lambda p: "local"
        result = handler.determine_source(Path("/home/user/.llm-orc/ensembles"))
        assert result == "local"

    def test_library_when_library_in_path(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """A directory classified 'library' is 'library'."""
        mock_config_manager.classify_tier = lambda p: "library"
        result = handler.determine_source(Path("/home/user/.llm-orc/library/ensembles"))
        assert result == "library"

    def test_global_for_other_paths(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """A directory outside every tier ('unknown') is 'global'."""
        mock_config_manager.classify_tier = lambda p: "unknown"
        result = handler.determine_source(Path("/usr/share/llm-orc/ensembles"))
        assert result == "global"


# ---------------------------------------------------------------------------
# read_ensemble (lines 127-147)
# ---------------------------------------------------------------------------


class TestReadEnsemble:
    """read_ensemble returns structured config or raises."""

    async def test_returns_ensemble_dict(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Found ensemble is returned as a dict with agents list."""
        agent = _fake_agent("worker", model_profile="gpt-4", depends_on=["dep-1"])
        config = _fake_ensemble_config("my-ens", "desc", [agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake/dir"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("my-ens")

        assert result["name"] == "my-ens"
        assert result["description"] == "desc"
        assert len(result["agents"]) == 1
        assert result["agents"][0]["name"] == "worker"
        assert result["agents"][0]["model_profile"] == "gpt-4"
        assert result["agents"][0]["depends_on"] == ["dep-1"]

    async def test_agent_without_model_profile_uses_none(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """An agent without model_profile attribute gets None."""
        agent = MagicMock(spec=[])  # no model_profile attribute
        agent.name = "bare-agent"
        agent.depends_on = []
        config = _fake_ensemble_config(agents=[agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("bare-ensemble")
        assert result["agents"][0]["model_profile"] is None

    async def test_agent_with_none_depends_on_returns_empty_list(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Agent with depends_on=None is normalised to empty list."""
        agent = _fake_agent(depends_on=None)
        agent.depends_on = None
        config = _fake_ensemble_config(agents=[agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("x")
        assert result["agents"][0]["depends_on"] == []

    async def test_raises_when_not_found(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Ensemble not found in any dir raises ValueError."""
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = None

        with pytest.raises(ValueError, match="Ensemble not found: missing"):
            await handler.read_ensemble("missing")

    async def test_searches_all_dirs_before_raising(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """All ensemble directories are searched before raising."""
        mock_config_manager.get_ensembles_dirs.return_value = ["/a", "/b", "/c"]
        mock_ensemble_loader.find_ensemble.return_value = None

        with pytest.raises(ValueError, match="x"):
            await handler.read_ensemble("x")

        assert mock_ensemble_loader.find_ensemble.call_count == 3

    async def test_preserves_ensemble_agent_properties(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Ensemble-reference agents retain ensemble, input_key, fan_out."""
        agent = _fake_agent(
            name="searcher",
            model_profile=None,
            ensemble="web-searcher",
            input_key="queries",
            fan_out=True,
            when="${classifier.topic} == 'search'",
        )
        config = _fake_ensemble_config("composed", agents=[agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("composed")

        serialized = result["agents"][0]
        assert serialized["ensemble"] == "web-searcher"
        assert serialized["input_key"] == "queries"
        assert serialized["fan_out"] is True
        assert serialized["when"] == "${classifier.topic} == 'search'"

    async def test_preserves_script_agent_properties(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Script agents retain script, parameters, input_key."""
        agent = _fake_agent(
            name="searcher",
            model_profile=None,
            script="scripts/search.py",
            input_key="query",
            parameters={"limit": 10},
        )
        config = _fake_ensemble_config("script-ens", agents=[agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("script-ens")

        serialized = result["agents"][0]
        assert serialized["script"] == "scripts/search.py"
        assert serialized["input_key"] == "query"
        assert serialized["parameters"] == {"limit": 10}

    async def test_loop_agent_is_json_serializable(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Loop agents serialize to JSON-safe dicts (not raw LoopSpec)."""
        from llm_orc.schemas.agent_config import LoopAgentConfig, LoopSpec

        agent = LoopAgentConfig(
            name="looper",
            loop=LoopSpec(body="body-ens", until="${done}", max_iterations=5),
        )
        config = _fake_ensemble_config("loop-ens", agents=[agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("loop-ens")

        # Must be JSON serializable — this is the MCP path
        json.dumps(result)
        serialized = result["agents"][0]
        assert serialized["loop"]["body"] == "body-ens"
        assert serialized["loop"]["until"] == "${done}"
        assert serialized["loop"]["max_iterations"] == 5

    async def test_real_config_objects_round_trip(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """Real AgentConfig objects produce JSON-safe output."""
        from llm_orc.schemas.agent_config import (
            EnsembleAgentConfig,
            LlmAgentConfig,
            ScriptAgentConfig,
        )

        agents = [
            LlmAgentConfig(name="writer", model_profile="gpt-4"),
            EnsembleAgentConfig(name="ref", ensemble="other"),
            ScriptAgentConfig(name="sc", script="echo hi"),
        ]
        config = _fake_ensemble_config("mixed-ens", agents=agents)
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("mixed-ens")

        json.dumps(result)
        assert result["agents"][0]["model_profile"] == "gpt-4"
        assert result["agents"][1]["ensemble"] == "other"
        assert result["agents"][2]["script"] == "echo hi"

    async def test_preserves_on_dependency_failure(
        self,
        handler: ResourceHandler,
        mock_config_manager: Any,
        mock_ensemble_loader: Any,
    ) -> None:
        """A node marked on_dependency_failure: run round-trips through
        the JSON resource read (fail-closed-composition, #200)."""
        from llm_orc.schemas.agent_config import ScriptAgentConfig

        agent = ScriptAgentConfig(
            name="shape",
            script="shape.py",
            depends_on=["seat"],
            on_dependency_failure="run",
        )
        config = _fake_ensemble_config("serving", agents=[agent])
        mock_config_manager.get_ensembles_dirs.return_value = ["/fake"]
        mock_ensemble_loader.find_ensemble.return_value = config

        result = await handler.read_ensemble("serving")

        assert result["agents"][0]["on_dependency_failure"] == "run"


# ---------------------------------------------------------------------------
# read_artifact (lines 204-211)
# ---------------------------------------------------------------------------


class TestReadArtifact:
    """read_artifact reads execution.json or raises."""

    async def test_returns_parsed_json(
        self, handler: ResourceHandler, tmp_path: Path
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
        self, handler: ResourceHandler, tmp_path: Path
    ) -> None:
        """Missing execution.json raises ValueError."""
        handler.get_artifacts_dir = MagicMock(return_value=tmp_path)  # type: ignore[method-assign]

        with pytest.raises(ValueError, match="Artifact not found"):
            await handler.read_artifact("ens", "no-such-id")


# ---------------------------------------------------------------------------
# read_metrics (lines 222-248)
# ---------------------------------------------------------------------------


class TestReadMetrics:
    """read_metrics aggregates artifact statistics."""

    async def test_empty_artifacts_returns_zeros(
        self, handler: ResourceHandler
    ) -> None:
        """No artifacts → all metrics are zero."""
        handler.read_artifacts = AsyncMock(return_value=[])  # type: ignore[method-assign]

        result = await handler.read_metrics("ens")

        assert result["total_executions"] == 0
        assert result["success_rate"] == 0.0
        assert result["avg_duration"] == 0.0
        assert result["avg_cost"] == 0.0

    async def test_success_rate_calculated(self, handler: ResourceHandler) -> None:
        """success_rate is the fraction of artifacts with status 'success'."""
        artifacts: list[dict[str, Any]] = [
            {"status": "success", "duration": 1.0},
            {"status": "error", "duration": 2.0},
            {"status": "success", "duration": 3.0},
        ]
        handler.read_artifacts = AsyncMock(return_value=artifacts)  # type: ignore[method-assign]

        result = await handler.read_metrics("ens")

        assert result["success_rate"] == pytest.approx(2 / 3)
        assert result["total_executions"] == 3

    async def test_avg_duration_numeric(self, handler: ResourceHandler) -> None:
        """avg_duration is the mean of numeric duration values."""
        artifacts: list[dict[str, Any]] = [
            {"status": "success", "duration": 4.0},
            {"status": "success", "duration": 6.0},
        ]
        handler.read_artifacts = AsyncMock(return_value=artifacts)  # type: ignore[method-assign]

        result = await handler.read_metrics("ens")

        assert result["avg_duration"] == pytest.approx(5.0)

    async def test_avg_duration_string_seconds(self, handler: ResourceHandler) -> None:
        """Duration values like '3.5s' are parsed to float."""
        artifacts: list[dict[str, Any]] = [
            {"status": "success", "duration": "2.0s"},
            {"status": "success", "duration": "4.0s"},
        ]
        handler.read_artifacts = AsyncMock(return_value=artifacts)  # type: ignore[method-assign]

        result = await handler.read_metrics("ens")

        assert result["avg_duration"] == pytest.approx(3.0)

    async def test_none_duration_treated_as_zero(
        self, handler: ResourceHandler
    ) -> None:
        """A None duration is treated as 0.0 when computing the average."""
        artifacts: list[dict[str, Any]] = [
            {"status": "success", "duration": None},
            {"status": "success", "duration": 4.0},
        ]
        handler.read_artifacts = AsyncMock(return_value=artifacts)  # type: ignore[method-assign]

        result = await handler.read_metrics("ens")

        assert result["avg_duration"] == pytest.approx(2.0)

    async def test_unparseable_string_duration_treated_as_zero(
        self, handler: ResourceHandler
    ) -> None:
        """A string duration without a trailing 's' is treated as 0.0."""
        artifacts: list[dict[str, Any]] = [
            {"status": "success", "duration": "not-a-number"},
        ]
        handler.read_artifacts = AsyncMock(return_value=artifacts)  # type: ignore[method-assign]

        result = await handler.read_metrics("ens")

        assert result["avg_duration"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# read_profiles (lines 261-273)
# ---------------------------------------------------------------------------


class TestReadProfiles:
    """read_profiles returns a list of profile dicts."""

    async def test_returns_profiles_list(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """Each profile entry has name, provider, model."""
        mock_config_manager.get_model_profiles_and_sources.return_value = (
            {
                "gpt4": {"provider": "openai", "model": "gpt-4"},
                "llama3": {"provider": "llama-server", "model": "llama3"},
            },
            dict.fromkeys(["gpt4", "llama3"], Path("p.yaml")),
        )

        result = await handler.read_profiles()

        names = {p["name"] for p in result}
        assert names == {"gpt4", "llama3"}
        gpt4 = next(p for p in result if p["name"] == "gpt4")
        assert gpt4["provider"] == "openai"
        assert gpt4["model"] == "gpt-4"

    async def test_missing_provider_defaults_to_unknown(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """A profile dict without 'provider' key defaults to 'unknown'."""
        mock_config_manager.get_model_profiles_and_sources.return_value = (
            {
                "bare": {"model": "x"},
            },
            dict.fromkeys(["bare"], Path("p.yaml")),
        )

        result = await handler.read_profiles()

        assert result[0]["provider"] == "unknown"

    async def test_missing_model_defaults_to_unknown(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """A profile dict without 'model' key defaults to 'unknown'."""
        mock_config_manager.get_model_profiles_and_sources.return_value = (
            {
                "bare": {"provider": "llama-server"},
            },
            dict.fromkeys(["bare"], Path("p.yaml")),
        )

        result = await handler.read_profiles()

        assert result[0]["model"] == "unknown"

    async def test_empty_profiles_returns_empty_list(
        self, handler: ResourceHandler, mock_config_manager: Any
    ) -> None:
        """No profiles → empty list."""
        mock_config_manager.get_model_profiles_and_sources.return_value = ({}, {})

        result = await handler.read_profiles()

        assert result == []


# ---------------------------------------------------------------------------
# get_artifacts_dir (lines 281-293)
# ---------------------------------------------------------------------------


class TestGetArtifactsDir:
    """get_artifacts_dir resolves the correct artifacts directory."""

    def test_returns_global_config_dir_when_named_artifacts_and_exists(
        self, handler: ResourceHandler, tmp_path: Path, mock_config_manager: Any
    ) -> None:
        """If global_config_dir is itself named 'artifacts' and exists, return it."""
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()
        mock_config_manager.global_config_dir = str(artifacts_dir)

        result = handler.get_artifacts_dir()

        assert result == artifacts_dir

    def test_returns_project_artifacts_when_project_has_local_dir(
        self, handler: ResourceHandler, tmp_path: Path, mock_config_manager: Any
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
        handler: ResourceHandler,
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
        handler: ResourceHandler,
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
        handler: ResourceHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Returns [] when the ensemble artifacts dir doesn't exist."""
        mock_config_manager.global_config_dir = str(tmp_path)
        patch_target = "llm_orc.services.handlers.resource_handler.Path.cwd"
        with patch(patch_target, return_value=tmp_path):
            result = await handler.read_artifacts("no-such")

        assert result == []

    async def test_lists_valid_artifact(
        self,
        handler: ResourceHandler,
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
        patch_target = "llm_orc.services.handlers.resource_handler.Path.cwd"
        with patch(patch_target, return_value=tmp_path):
            result = await handler.read_artifacts("my-ens")

        assert len(result) == 1
        assert result[0]["id"] == "20240101_120000"
        assert result[0]["status"] == "completed"
        assert result[0]["duration"] == 3.5

    async def test_skips_non_dir_entries(
        self,
        handler: ResourceHandler,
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
        handler: ResourceHandler,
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
        handler: ResourceHandler,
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


# -------------------------------------------------------------------
# read_metrics parse_duration ValueError — lines 242-243
# -------------------------------------------------------------------


class TestParseDurationValueError:
    """Covers the ValueError branch in parse_duration."""

    async def test_unparseable_duration_string(
        self,
        handler: ResourceHandler,
        tmp_path: Path,
        mock_config_manager: Any,
    ) -> None:
        """Duration string like 'not-a-numbers' returns 0."""
        arts = tmp_path / ".llm-orc" / "artifacts" / "my-ens"
        run_dir = arts / "run-1"
        run_dir.mkdir(parents=True)
        execution = {
            "metadata": {
                "started_at": "t",
                "duration": "not-a-numbers",
                "agents_used": 1,
            },
            "results": {
                "a": {"status": "success"},
            },
            "status": "completed",
        }
        (run_dir / "execution.json").write_text(json.dumps(execution))
        mock_config_manager.global_config_dir = str(tmp_path / "global")
        mock_config_manager.local_config_dir = tmp_path / ".llm-orc"
        result = await handler.read_metrics("my-ens")

        assert result["avg_duration"] == 0.0


class TestArtifactsDirFollowsState:
    def test_no_project_reads_the_state_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        handler = ResourceHandler(
            ConfigurationManager(project_dir=tmp_path / "noproj", provision=False),
            EnsembleLoader(),
        )

        expected = tmp_path / "xdg" / "llm-orc" / "artifacts"
        assert handler.get_artifacts_dir() == expected

    def test_project_reads_its_dot_dir(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc").mkdir()
        handler = ResourceHandler(
            ConfigurationManager(project_dir=tmp_path, provision=False),
            EnsembleLoader(),
        )
        assert handler.get_artifacts_dir() == tmp_path / ".llm-orc" / "artifacts"


class TestDetermineSourceUsesTiers:
    def test_packaged_dir_reports_packaged(
        self, tmp_path: Path, packaged_serving_project: Path
    ) -> None:
        handler = ResourceHandler(
            ConfigurationManager(project_dir=tmp_path / "noproj", provision=False),
            EnsembleLoader(),
        )
        source = handler.determine_source(packaged_serving_project / "ensembles")
        assert source == "packaged"

    async def test_listing_labels_packaged_ensembles(
        self, tmp_path: Path, packaged_serving_project: Path
    ) -> None:
        handler = ResourceHandler(
            ConfigurationManager(project_dir=tmp_path / "noproj", provision=False),
            EnsembleLoader(),
        )
        entries = await handler.read_ensembles()
        sources = {e["name"]: e["source"] for e in entries}
        assert sources["serving"] == "packaged"
        assert sources["child"] == "packaged"


class TestClientEffectSerialization:
    """A client-effect agent keeps its kind, command and args when read."""

    def test_the_serialized_agent_keeps_client_command_and_args(self) -> None:
        from llm_orc.schemas.agent_config import ClientEffectAgentConfig
        from llm_orc.services.handlers.resource_handler import _serialize_agent

        agent = ClientEffectAgentConfig(
            name="run",
            client="run",
            command="pytest",
            args={"paths": ["tests"]},
            depends_on=["pick"],
        )
        serialized = _serialize_agent(agent)
        assert serialized["client"] == "run"
        assert serialized["command"] == "pytest"
        assert serialized["args"] == {"paths": ["tests"]}
