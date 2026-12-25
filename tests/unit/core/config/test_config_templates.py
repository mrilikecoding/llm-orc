"""ConfigurationManager's own use of its template provider."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest


@pytest.fixture
def no_setup() -> Generator[None, None, None]:
    """Keep the manager from writing a global config."""
    manager = "llm_orc.core.config.config_manager.ConfigurationManager"
    with (
        patch(f"{manager}._setup_default_config"),
        patch(f"{manager}._setup_default_ensembles"),
        patch(f"{manager}._copy_profile_templates"),
    ):
        yield


class TestConfigurationManagerTemplateIntegration:
    """Test configuration manager integration with library templates."""

    def test_setup_default_config_uses_library_template(self) -> None:
        """Should use library template for default config setup."""
        from unittest.mock import MagicMock, patch

        from llm_orc.core.config.config_manager import ConfigurationManager

        mock_provider = MagicMock()
        mock_provider.get_template_content.return_value = """
model_profiles:
  default:
    model: claude-3-5-sonnet-20241022
    provider: anthropic
"""

        with (
            patch("llm_orc.core.config.config_manager.Path.home") as mock_home,
            patch("llm_orc.core.config.config_manager.Path.mkdir"),
            patch("llm_orc.core.config.config_manager.Path.exists") as mock_exists,
            patch("builtins.open", mock_open()) as mock_file,
        ):
            # Setup mock paths
            mock_home.return_value = Path("/home/test")
            mock_exists.return_value = False  # Config doesn't exist yet

            # Create config manager (triggers _setup_default_config)
            ConfigurationManager(template_provider=mock_provider)

            # Verify template was fetched via the provider
            mock_provider.get_template_content.assert_called_with("global-config.yaml")

            # Verify file was written
            mock_file.assert_called()

    def test_init_local_config_uses_library_template(self) -> None:
        """Should use library template for local config initialization."""
        from unittest.mock import MagicMock, patch

        from llm_orc.core.config.config_manager import ConfigurationManager

        mock_provider = MagicMock()
        mock_provider.get_template_content.side_effect = [
            """# Global config template
model_profiles:
  default:
    model: claude-3-5-sonnet-20241022
    provider: anthropic
""",
            """# Local project configuration for {project_name}
project:
  name: "{project_name}"
""",
            """name: example-local-ensemble
description: Example ensemble
""",
        ]

        with (
            patch("llm_orc.core.config.config_manager.Path.home") as mock_home,
            patch("llm_orc.core.config.config_manager.Path.cwd") as mock_cwd,
            patch("llm_orc.core.config.config_manager.Path.mkdir"),
            patch("llm_orc.core.config.config_manager.Path.exists") as mock_exists,
            patch("builtins.open", mock_open()),
        ):
            # Setup mock paths
            mock_home.return_value = Path("/home/test")
            mock_cwd.return_value = Path("/project")
            mock_exists.return_value = False

            # Create config manager and initialize local config
            config_manager = ConfigurationManager(template_provider=mock_provider)
            config_manager.init_local_config("test-project")

            # Verify templates were fetched via the provider (global + local + ensemble)
            assert mock_provider.get_template_content.call_count == 3
            mock_provider.get_template_content.assert_any_call("global-config.yaml")
            mock_provider.get_template_content.assert_any_call("local-config.yaml")
            mock_provider.get_template_content.assert_any_call(
                "example-local-ensemble.yaml"
            )

    @pytest.mark.usefixtures("no_setup")
    def test_template_content_fallback_mechanism(self) -> None:
        """Should have fallback mechanism when provider cannot find the template."""
        from unittest.mock import MagicMock, patch

        from llm_orc.core.config.config_manager import ConfigurationManager

        mock_provider = MagicMock()
        mock_provider.get_template_content.side_effect = FileNotFoundError(
            "Template not found"
        )

        # Create config manager with a provider that raises FileNotFoundError
        config_manager = ConfigurationManager(template_provider=mock_provider)

        with (
            patch("builtins.open", mock_open(read_data="fallback_content")),
            patch("llm_orc.core.config.config_manager.Path.exists", return_value=True),
        ):
            # Should fallback to local template
            result = config_manager._get_template_config_content("test.yaml")

            assert result == "fallback_content"
            mock_provider.get_template_content.assert_called_with("test.yaml")
