"""Tests for script and artifact CLI commands."""

from click.testing import CliRunner

from llm_orc.cli import cli


class TestScriptCommands:
    """Test script management CLI commands."""

    def test_scripts_group_exists(self) -> None:
        """Test that scripts command group exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["scripts", "--help"])

        assert result.exit_code == 0
        assert "Script management commands" in result.output


class TestArtifactCommands:
    """Test artifact management CLI commands."""

    def test_artifacts_group_exists(self) -> None:
        """Test that artifacts command group exists."""
        runner = CliRunner()
        result = runner.invoke(cli, ["artifacts", "--help"])

        assert result.exit_code == 0
        assert "Artifact management commands" in result.output


class TestCommandIntegration:
    """Test integration of script and artifact commands with main CLI."""

    def test_scripts_command_group_registered(self) -> None:
        """Test that scripts command group is registered with main CLI."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])

        assert result.exit_code == 0
        assert "scripts" in result.output

    def test_artifacts_command_group_registered(self) -> None:
        """Test that artifacts command group is registered with main CLI."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])

        assert result.exit_code == 0
        assert "artifacts" in result.output

    def test_command_aliases_exist(self) -> None:
        """Test that command aliases exist for scripts and artifacts."""
        runner = CliRunner()

        # Test scripts alias
        result = runner.invoke(cli, ["sc", "--help"])
        assert result.exit_code == 0
        assert "Script management commands" in result.output

        # Test artifacts alias
        result = runner.invoke(cli, ["ar", "--help"])
        assert result.exit_code == 0
        assert "Artifact management commands" in result.output
