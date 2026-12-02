"""Tests for CLI interface."""

import tempfile
from collections.abc import Generator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import yaml
from click.testing import CliRunner

from llm_orc.cli import cli
from llm_orc.cli_modules.utils.config_utils import get_available_providers
from tests.unit.cli.prepared_service import use_prepared_run


@pytest.fixture(autouse=True)
def mock_expensive_file_operations() -> Generator[None, None, None]:
    """Mock expensive file I/O operations for CLI tests."""
    # Mock only the expensive I/O operations, not entire subsystems
    with patch(
        "llm_orc.core.config.config_manager.ConfigurationManager._setup_default_config"
    ):
        with patch(
            "llm_orc.core.config.config_manager.ConfigurationManager._setup_default_ensembles"
        ):
            with patch(
                "llm_orc.core.config.config_manager.ConfigurationManager._copy_profile_templates"
            ):
                yield


class TestCLI:
    """Test CLI interface."""

    def test_cli_help(self) -> None:
        """Test that CLI shows help message."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "llm orchestra" in result.output.lower()

    def test_cli_invoke_command_exists(self) -> None:
        """Test that invoke command exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["invoke", "--help"])
        assert result.exit_code == 0
        assert "invoke" in result.output.lower()

    def test_cli_invoke_requires_ensemble_name(self) -> None:
        """Test that invoke command requires ensemble name."""
        runner = CliRunner()
        result = runner.invoke(cli, ["invoke"])
        assert result.exit_code != 0
        assert (
            "ensemble" in result.output.lower() or "required" in result.output.lower()
        )

    def test_cli_invoke_with_ensemble_name(self) -> None:
        """Test basic ensemble invocation."""
        runner = CliRunner()
        result = runner.invoke(cli, ["invoke", "test_ensemble"])
        # Should fail because ensemble doesn't exist
        assert result.exit_code != 0
        # Either no ensemble directories found or ensemble not found in existing dirs
        assert (
            "No ensemble directories found" in result.output
            or "test_ensemble" in result.output
        )

    def test_cli_invoke_with_config_option(self, tmp_path: Path) -> None:
        """Test invoke command accepts config directory option."""
        runner = CliRunner()
        # its own empty directory: the system temp directory is shared with
        # every other test and changes while it is searched
        result = runner.invoke(
            cli, ["invoke", "--config-dir", str(tmp_path), "test_ensemble"]
        )
        assert result.exit_code != 0
        # Should show that it's looking in the specified config directory
        assert "test_ensemble" in result.output

    def test_cli_list_command_exists(self) -> None:
        """Test that list-ensembles command exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["list-ensembles", "--help"])
        assert result.exit_code == 0
        assert "list" in result.output.lower() or "ensemble" in result.output.lower()

    def test_cli_list_ensembles_with_actual_configs(self) -> None:
        """Test listing ensembles when config files exist."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a test ensemble file
            ensemble = {
                "name": "test_ensemble",
                "description": "A test ensemble for CLI testing",
                "agents": [{"name": "agent1", "model_profile": "claude-3-sonnet"}],  # noqa: E501
                "coordinator": {"synthesis_prompt": "Test", "output_format": "json"},
            }

            with open(f"{temp_dir}/test_ensemble.yaml", "w") as f:
                yaml.dump(ensemble, f)

            runner = CliRunner()
            result = runner.invoke(cli, ["list-ensembles", "--config-dir", temp_dir])
            assert result.exit_code == 0
            assert "test_ensemble" in result.output
            assert "A test ensemble for CLI testing" in result.output

    def test_cli_invoke_existing_ensemble(self) -> None:
        """Test invoking an ensemble that exists."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a test ensemble file
            ensemble = {
                "name": "working_ensemble",
                "description": "A working test ensemble",
                "agents": [
                    {
                        "name": "agent1",
                        "model_profile": "claude-3-sonnet",
                    },
                    {
                        "name": "agent2",
                        "model_profile": "claude-3-sonnet",
                    },
                ],
                "coordinator": {
                    "synthesis_prompt": "Combine results",
                    "output_format": "json",
                },
            }

            with open(f"{temp_dir}/working_ensemble.yaml", "w") as f:
                yaml.dump(ensemble, f)

            mock_result = {
                "results": {
                    "agent1": {"response": "test"},
                    "agent2": {"response": "test"},
                },
                "deliverable": "Combined results",
                "status": "success",
            }

            mock_executor = MagicMock()
            mock_executor.execute = AsyncMock(return_value=mock_result)

            async def mock_streaming(*args: object, **kwargs: object) -> object:
                yield {
                    "type": "complete",
                    "results": mock_result["results"],
                    "deliverable": "Combined results",
                }

            mock_executor.execute_streaming = mock_streaming

            from llm_orc.core.config.ensemble_config import EnsembleLoader

            real_loader = EnsembleLoader()
            mock_service = Mock()
            mock_service.config_manager = Mock()
            use_prepared_run(mock_service, mock_executor)
            mock_service.find_ensemble_in_dir.side_effect = lambda name, dir_path: (
                real_loader.find_ensemble(dir_path, name)
            )

            with patch("llm_orc.cli_commands._get_service", return_value=mock_service):
                runner = CliRunner()
                result = runner.invoke(
                    cli,
                    ["invoke", "--config-dir", temp_dir, "working_ensemble"],
                )
                assert "working_ensemble" in result.output
                assert result.exit_code == 0 or "execution" in result.output.lower()

    def test_cli_list_ensembles_grouped_output(self) -> None:
        """Test that list-ensembles groups ensembles by location."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp_global_dir:
            with tempfile.TemporaryDirectory() as temp_local_dir:
                # Create mock global config
                global_config_path = Path(temp_global_dir)
                global_ensembles_path = global_config_path / "ensembles"
                global_ensembles_path.mkdir(parents=True)

                # Create mock local config
                local_config_path = Path(temp_local_dir)
                local_ensembles_path = local_config_path / "ensembles"
                local_ensembles_path.mkdir(parents=True)

                # Create global ensemble
                global_ensemble = {
                    "name": "global_ensemble",
                    "description": "Global ensemble for testing",
                    "agents": [{"name": "agent1", "model_profile": "claude-3-sonnet"}],
                    "coordinator": {
                        "synthesis_prompt": "Test",
                        "output_format": "json",
                    },
                }
                with open(global_ensembles_path / "global_ensemble.yaml", "w") as f:
                    yaml.dump(global_ensemble, f)

                # Create local ensemble
                local_ensemble = {
                    "name": "local_ensemble",
                    "description": "Local ensemble for testing",
                    "agents": [{"name": "agent1", "model_profile": "claude-3-sonnet"}],
                    "coordinator": {
                        "synthesis_prompt": "Test",
                        "output_format": "json",
                    },
                }
                with open(local_ensembles_path / "local_ensemble.yaml", "w") as f:
                    yaml.dump(local_ensemble, f)

                # Mock _get_service to return a service using our test directories
                from llm_orc.core.config.ensemble_config import EnsembleLoader

                loader = EnsembleLoader()
                local_ens = loader.list_ensembles(str(local_ensembles_path))
                global_ens = loader.list_ensembles(str(global_ensembles_path))

                mock_config_manager = Mock()
                mock_config_manager.global_config_dir = global_config_path
                mock_config_manager.local_config_dir = local_config_path
                mock_config_manager.get_ensembles_dirs.return_value = [
                    local_ensembles_path,
                    global_ensembles_path,
                ]

                mock_service = Mock()
                mock_service.config_manager = mock_config_manager
                mock_service.list_ensembles_grouped.return_value = {
                    "local": local_ens,
                    "library": [],
                    "global": global_ens,
                    "packaged": [],
                }

                with patch(
                    "llm_orc.cli_commands._get_service",
                    return_value=mock_service,
                ):
                    runner = CliRunner()
                    result = runner.invoke(cli, ["list-ensembles"])

                    assert result.exit_code == 0

                    # Check that both ensembles are listed
                    assert "local_ensemble" in result.output
                    assert "global_ensemble" in result.output
                    assert "Local ensemble for testing" in result.output
                    assert "Global ensemble for testing" in result.output

                    # Check that they are grouped by location
                    assert "📁 Local Repo (.llm-orc/ensembles):" in result.output
                    expected_global_label = (
                        f"🌐 Global ({global_config_path}/ensembles):"
                    )
                    assert expected_global_label in result.output

                    # Check that local appears before global in output
                    local_index = result.output.find("📁 Local Repo")
                    global_index = result.output.find("🌐 Global")
                    assert local_index < global_index

    def test_auth_setup_provider_selection(self) -> None:
        """Test that auth setup shows only supported providers."""
        from llm_orc.providers.registry import provider_registry

        # Test that we have the expected providers
        providers = provider_registry.list_providers()
        provider_keys = [p.key for p in providers]

        # Should include the specific provider keys
        assert "anthropic-api" in provider_keys
        assert "google-gemini" in provider_keys
        assert "llama-server" in provider_keys

        # Should not include generic "anthropic" or "google"
        assert "anthropic" not in provider_keys
        assert "google" not in provider_keys

    def testget_available_providers_with_auth_and_router(self) -> None:
        """get_available_providers with credentials and a reachable router."""
        with tempfile.TemporaryDirectory() as temp_dir:
            global_config_dir = Path(temp_dir)

            # Create mock config manager
            mock_config_manager = Mock()
            mock_config_manager.global_config_dir = global_config_dir

            # Create auth files
            (global_config_dir / "credentials.yaml").touch()
            (global_config_dir / ".encryption_key").touch()

            # Mock CredentialStorage to return test providers
            with patch(
                "llm_orc.cli_modules.utils.config_utils.CredentialStorage"
            ) as mock_storage_class:
                mock_storage = Mock()
                mock_storage.list_providers.return_value = [
                    "anthropic-api",
                    "google-gemini",
                ]
                mock_storage_class.return_value = mock_storage

                # Mock a reachable llama-server router (#90)
                with patch(
                    "llm_orc.cli_modules.utils.config_utils.LlamaServerClient"
                ) as client_cls:
                    client_cls.from_base_url.return_value.models.return_value = []

                    # Test the function
                    providers = get_available_providers(mock_config_manager)

                    # Should include authenticated providers + the router
                    assert "anthropic-api" in providers
                    assert "google-gemini" in providers
                    assert "llama-server" in providers
                    assert len(providers) == 3

    def testget_available_providers_no_auth_no_router(self) -> None:
        """get_available_providers with no credentials and no router."""
        with tempfile.TemporaryDirectory() as temp_dir:
            global_config_dir = Path(temp_dir)

            # Create mock config manager (no auth files)
            mock_config_manager = Mock()
            mock_config_manager.global_config_dir = global_config_dir

            # Mock an unreachable router (#90)
            with patch(
                "llm_orc.cli_modules.utils.config_utils.LlamaServerClient"
            ) as client_cls:
                client_cls.from_base_url.return_value.models.side_effect = OSError(
                    "Connection refused"
                )

                # Test the function
                providers = get_available_providers(mock_config_manager)

                # Should be empty
                assert len(providers) == 0

    def testget_available_providers_auth_only(self) -> None:
        """Test get_available_providers with only authentication."""
        with tempfile.TemporaryDirectory() as temp_dir:
            global_config_dir = Path(temp_dir)

            # Create mock config manager
            mock_config_manager = Mock()
            mock_config_manager.global_config_dir = global_config_dir

            # Create auth files
            (global_config_dir / "credentials.yaml").touch()

            # Mock CredentialStorage
            with patch(
                "llm_orc.cli_modules.utils.config_utils.CredentialStorage"
            ) as mock_storage_class:
                mock_storage = Mock()
                mock_storage.list_providers.return_value = ["anthropic-api"]
                mock_storage_class.return_value = mock_storage

                # Mock ollama not available
                with patch("requests.get") as mock_requests_get:
                    mock_requests_get.side_effect = Exception("Connection refused")

                    # Test the function
                    providers = get_available_providers(mock_config_manager)

                    # Should only include authenticated provider
                    assert "anthropic-api" in providers
                    assert "llama-server" not in providers
                    assert len(providers) == 1

    def test_config_check_global_command_exists(self) -> None:
        """Test that config check-global command exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "check-global", "--help"])
        assert result.exit_code == 0
        assert "global" in result.output.lower()

    def test_config_check_local_command_exists(self) -> None:
        """Test that config check-local command exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "check-local", "--help"])
        assert result.exit_code == 0
        assert "local" in result.output.lower()

    def test_config_check_unified_command_exists(self) -> None:
        """Test that unified config check command exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "check", "--help"])
        assert result.exit_code == 0
        assert "configuration" in result.output.lower()

    def test_config_check_unified_shows_legend(self) -> None:
        """Test that unified config check shows accessibility legend."""
        with tempfile.TemporaryDirectory() as temp_dir:
            global_config_dir = Path(temp_dir)

            # Create minimal config structure
            config_file = global_config_dir / "config.yaml"
            config_file.parent.mkdir(parents=True, exist_ok=True)
            with open(config_file, "w") as f:
                yaml.dump({"model_profiles": {}}, f)

            # Mock configuration manager
            with patch(
                "llm_orc.cli_modules.commands.config_commands.ConfigurationManager"
            ) as mock_config_manager_class:
                mock_config_manager = Mock()
                mock_config_manager.global_config_dir = global_config_dir
                mock_config_manager.local_config_dir = None
                mock_config_manager.load_project_config.return_value = None
                mock_config_manager_class.return_value = mock_config_manager

                # Mock get_available_providers
                with patch(
                    "llm_orc.cli_commands.get_available_providers"
                ) as mock_get_providers:
                    mock_get_providers.return_value = set()

                    runner = CliRunner()
                    result = runner.invoke(cli, ["config", "check"])

                    # Should show legend with accessibility symbols
                    assert "Configuration Status Legend:" in result.output
                    assert "🟢 Ready to use" in result.output
                    assert "🟥 Needs setup" in result.output

    def test_config_check_global_shows_availability_indicators(self) -> None:
        """Test that global config check shows availability indicators."""
        with tempfile.TemporaryDirectory() as temp_dir:
            global_config_dir = Path(temp_dir)

            # Create config with test profiles
            config_file = global_config_dir / "config.yaml"
            config_file.parent.mkdir(parents=True, exist_ok=True)
            config_data = {
                "model_profiles": {
                    "available-profile": {
                        "model": "test-model",
                        "provider": "test-provider",
                        "system_prompt": "Test prompt",
                        "timeout_seconds": 30,
                    },
                    "unavailable-profile": {
                        "model": "test-model-2",
                        "provider": "missing-provider",
                        "system_prompt": "Test prompt 2",
                        "timeout_seconds": 60,
                    },
                }
            }
            with open(config_file, "w") as f:
                yaml.dump(config_data, f)

            # Mock configuration manager
            with patch(
                "llm_orc.cli_modules.commands.config_commands.ConfigurationManager"
            ) as mock_config_manager_class:
                mock_config_manager = Mock()
                mock_config_manager.global_config_dir = global_config_dir
                # Mock load_project_config to return empty config for this test
                mock_config_manager.load_project_config.return_value = {}
                mock_config_manager_class.return_value = mock_config_manager

                # Mock available providers (only test-provider available)
                with patch(
                    "llm_orc.cli_modules.commands.config_commands.get_available_providers"
                ) as mock_get_providers:
                    mock_get_providers.return_value = {"test-provider"}

                    runner = CliRunner()
                    result = runner.invoke(cli, ["config", "check-global"])

                    # Should show green for available, red for unavailable
                    assert "🟢 available-profile" in result.output
                    assert "🟥 unavailable-profile" in result.output
                    assert "test-provider" in result.output
                    assert "missing-provider" in result.output

    def test_config_check_local_shows_project_name_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that local config check shows project name at the top."""
        with tempfile.TemporaryDirectory() as temp_dir:
            local_config_dir = Path(temp_dir) / ".llm-orc"
            local_config_dir.mkdir(parents=True)

            # Create local config with project name
            config_file = local_config_dir / "config.yaml"
            config_data = {
                "project": {"name": "Test Project Name"},
                "model_profiles": {},
            }
            with open(config_file, "w") as f:
                yaml.dump(config_data, f)

            # Mock configuration manager
            with patch(
                "llm_orc.cli_modules.commands.config_commands.ConfigurationManager"
            ) as mock_config_manager_class:
                mock_config_manager = Mock()
                mock_config_manager.load_project_config.return_value = config_data
                mock_config_manager_class.return_value = mock_config_manager

                # Mock available providers
                with patch(
                    "llm_orc.cli_commands.get_available_providers"
                ) as mock_get_providers:
                    mock_get_providers.return_value = set()

                    # Change to temp directory to simulate being in a project
                    monkeypatch.chdir(temp_dir)

                    runner = CliRunner()
                    result = runner.invoke(cli, ["config", "check-local"])

                    # Should show project name in the header
                    assert (
                        "Local Configuration Status: Test Project Name" in result.output
                    )
