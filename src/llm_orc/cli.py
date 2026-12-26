"""Command line interface for llm-orc."""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click

from llm_orc.cli_commands import (
    invoke_ensemble,
    list_ensembles_command,
    list_profiles_command,
    remotes_command,
)
from llm_orc.cli_completion import (
    complete_ensemble_names,
    complete_library_ensemble_paths,
    complete_providers,
)
from llm_orc.cli_modules.commands.auth_commands import (
    add_auth_provider,
    auth_setup,
    list_auth_providers,
    logout_oauth_providers,
    remove_auth_provider,
    test_token_refresh,
)
from llm_orc.cli_modules.commands.config_commands import (
    check_global_config,
    check_local_config,
    init_local_config,
    reset_global_config,
    reset_local_config,
)
from llm_orc.cli_modules.commands.library_commands import (
    browse_library,
    copy_ensemble,
    list_categories,
    show_ensemble_info,
)
from llm_orc.cli_modules.commands.validation_commands import (
    validate_all_ensembles,
    validate_ensemble,
    validate_ensemble_category,
)


def _parse_bindings(
    _ctx: click.Context, _param: click.Parameter, values: tuple[str, ...]
) -> dict[str, str]:
    """``--bind a=b`` pairs as a dict; a value without ``=`` is a usage error."""
    bindings: dict[str, str] = {}
    for value in values:
        key, separator, target = value.partition("=")
        if not (separator and key and target):
            raise click.BadParameter(f"{value!r} is not NAME=TARGET")
        if key in bindings:
            raise click.BadParameter(f"{key!r} is bound twice")
        bindings[key] = target
    return bindings


def _bind_and_pull_options(command: Callable[..., Any]) -> Callable[..., Any]:
    """The ``--bind`` and ``--pull`` options of a command whose run goes
    through the preparation step, with one parsing for both commands."""
    command = click.option(
        "--pull",
        is_flag=True,
        default=False,
        help="Download a model this host lacks but can pull, then run",
    )(command)
    return click.option(
        "--bind",
        "bind",
        multiple=True,
        callback=_parse_bindings,
        help="Run a profile name on another profile: NAME=TARGET (repeatable)",
    )(command)


@click.group()
@click.version_option(package_name="llm-orchestra")
def cli() -> None:
    """LLM Orchestra - Multi-agent LLM communication system.

    \b
    Run an ensemble on another llm-orc serve (a remote). Name remotes in
    the global config.yaml (a project config is not read):
      remotes:
        remote-host:
          url: https://llm-orc.remote.example
    Then three steps:
      llm-orc remotes                                    list, with a probe
      llm-orc invoke NAME --remote remote-host --preflight   what it lacks
      llm-orc invoke NAME --remote remote-host           run
    The MCP tools are list_remotes, check_ensemble_runnable and invoke.
    """
    pass


@cli.command()
@click.option(
    "--shell",
    type=click.Choice(["bash", "zsh", "fish"], case_sensitive=False),
    help="Shell type for completion script (auto-detected if not specified)",
)
def completion(shell: str | None) -> None:
    """Generate shell completion script for llm-orc.

    To enable tab completion, run one of these commands:

    Bash:
      eval "$(_LLM_ORC_COMPLETE=bash_source llm-orc completion)"

    Zsh:
      eval "$(_LLM_ORC_COMPLETE=zsh_source llm-orc completion)"

    Fish:
      _LLM_ORC_COMPLETE=fish_source llm-orc completion | source

    You can also add the appropriate line to your shell's config file
    (~/.bashrc, ~/.zshrc, ~/.config/fish/config.fish) to enable completion permanently.
    """
    import os

    # Get shell from environment if not specified
    if shell is None:
        shell_env = os.environ.get("SHELL", "").split("/")[-1]
        if shell_env in ["bash", "zsh", "fish"]:
            shell = shell_env
        else:
            shell = "bash"  # Default to bash

    shell = shell.lower()
    complete_var = f"_LLM_ORC_COMPLETE={shell}_source"

    click.echo(f"# Tab completion for llm-orc ({shell})")
    click.echo("# Add this line to your shell config file:")

    if shell == "fish":
        click.echo(f"{complete_var} llm-orc completion | source")
    else:
        click.echo(f'eval "$({complete_var} llm-orc completion)"')


@cli.command()
@click.argument("ensemble_name", shell_complete=complete_ensemble_names)
@click.argument("input_data", required=False)
@click.option(
    "--config-dir",
    default=None,
    help=(
        "Directory of ensemble files, or a config directory (one with a "
        "config.yaml and an ensembles/ subdirectory; ensembles/ is scanned)"
    ),
)
@click.option(
    "--input-data",
    "--input",
    "input_data_option",
    default=None,
    help="Input data for the ensemble (alternative to positional argument)",
)
@click.option(
    "--input-file",
    "-f",
    "input_file",
    default=None,
    type=click.Path(exists=True),
    help="Read input data from a file",
)
@click.option(
    "--output-format",
    type=click.Choice(["json", "text"]),
    default=None,
    help="Output format for results (default: rich streaming interface)",
)
@click.option(
    "--streaming/--no-streaming",
    default=True,
    help="Enable streaming execution for real-time progress updates",
)
@click.option(
    "--max-concurrent",
    type=int,
    default=None,
    help="Maximum number of concurrent agents (overrides config)",
)
@click.option(
    "--detailed/--no-detailed",
    default=True,
    help="Show detailed results and performance metrics",
)
@_bind_and_pull_options
@click.option(
    "--remote",
    default=None,
    help="Run on another serve: a name from the global config or a URL",
)
@click.option(
    "--with-profile",
    "with_profile",
    multiple=True,
    help="Ship a local profile's definition with the run (repeatable, --remote)",
)
@click.option(
    "--persist",
    type=click.Choice(["global"]),
    default=None,
    help="Keep the shipped closure on the remote under its name (--remote)",
)
@click.option(
    "--preflight",
    is_flag=True,
    default=False,
    help="Check what the ensemble needs and print it; run nothing",
)
def invoke(
    ensemble_name: str,
    input_data: str | None,
    config_dir: str | None,
    input_data_option: str | None,
    input_file: str | None,
    output_format: str,
    streaming: bool,
    max_concurrent: int | None,
    detailed: bool,
    bind: dict[str, str],
    pull: bool,
    remote: str | None,
    with_profile: tuple[str, ...],
    persist: str | None,
    preflight: bool,
) -> None:
    """Invoke an ensemble of agents.

    \b
    Download a model this host lacks but can pull, then run:
      llm-orc invoke review "the diff" --pull
    Run a profile name on another profile:
      llm-orc invoke review "the diff" --bind seat=other
    Run on another serve, shipping the ensemble and what it needs:
      llm-orc invoke review "the diff" --remote remote-host
    A profile the remote lacks: bind it to one the remote has, or ship yours:
      llm-orc invoke review --remote remote-host --bind seat=other
      llm-orc invoke review --remote remote-host --with-profile seat
    Keep the shipped ensemble on the remote, to run it there by name:
      llm-orc invoke review --remote remote-host --persist global
    See what the ensemble needs, here or on a remote, without running it:
      llm-orc invoke review --preflight
      llm-orc invoke review --remote remote-host --preflight
    """
    if remote is None and (with_profile or persist):
        raise click.UsageError("--with-profile and --persist need --remote")
    if preflight and persist:
        raise click.UsageError(
            "--preflight cannot be used with --persist: a preflight stores nothing"
        )
    has_errors = invoke_ensemble(
        ensemble_name,
        input_data,
        config_dir,
        input_data_option,
        output_format,
        streaming,
        max_concurrent,
        detailed,
        input_file=input_file,
        bind=bind,
        pull=pull,
        remote=remote,
        with_profiles=with_profile,
        persist=persist,
        preflight=preflight,
    )
    if has_errors:
        sys.exit(1)


@cli.command()
@click.option(
    "--output-format",
    type=click.Choice(["json", "text"]),
    default=None,
    help="Output format (default: one line per remote)",
)
def remotes(output_format: str | None) -> None:
    """List the remotes in the global config, each with a health probe."""
    remotes_command(output_format)


@cli.command("list-ensembles")
@click.option(
    "--config-dir",
    default=None,
    help=(
        "Directory of ensemble files, or a config directory with an "
        "ensembles/ subdirectory (that subdirectory is scanned)"
    ),
)
def list_ensembles(config_dir: str | None) -> None:
    """List available ensembles."""
    list_ensembles_command(config_dir)


@cli.command("list-profiles")
def list_profiles() -> None:
    """List available model profiles with their provider/model details."""
    list_profiles_command()


@cli.command()
@click.option(
    "--project-name",
    default=None,
    help="Name for the project (defaults to directory name)",
)
def init(project_name: str | None) -> None:
    """Initialize llm-orc project with examples and configuration.

    Creates .llm-orc/ directory with:
      - Example ensembles demonstrating patterns
      - Configuration templates

    \b
    Examples:
      # Initialize with all defaults
      llm-orc init

      # Specify project name
      llm-orc init --project-name my-ensemble-project

    Ready! After init, try:
      llm-orc scripts list          # See installed primitives
      llm-orc list-ensembles        # See example ensembles
    """
    init_local_config(project_name)


@cli.group()
def config() -> None:
    """Configuration management commands."""
    pass


@config.command("reset-global")
@click.option(
    "--backup/--no-backup",
    default=True,
    help="Create backup of existing global config (default: True)",
)
@click.option(
    "--preserve-auth/--reset-auth",
    default=True,
    help="Preserve existing authentication credentials (default: True)",
)
@click.confirmation_option(
    prompt="This will reset your global LLM Orchestra configuration. Continue?"
)
def reset_global(backup: bool, preserve_auth: bool) -> None:
    """Reset global configuration to template defaults."""
    reset_global_config(backup, preserve_auth)


@config.command("check-global")
def check_global() -> None:
    """Check global configuration status."""
    check_global_config()


@config.command("reset-local")
@click.option(
    "--backup/--no-backup",
    default=True,
    help="Create backup of existing local config (default: True)",
)
@click.option(
    "--preserve-ensembles/--reset-ensembles",
    default=True,
    help="Preserve existing ensembles directory (default: True)",
)
@click.option(
    "--project-name",
    default=None,
    help="Name for the project (defaults to directory name)",
)
@click.confirmation_option(
    prompt="This will reset your local .llm-orc configuration. Continue?"
)
def reset_local(
    backup: bool, preserve_ensembles: bool, project_name: str | None
) -> None:
    """Reset local .llm-orc configuration to template defaults."""
    reset_local_config(backup, preserve_ensembles, project_name)


@config.command("check")
def check() -> None:
    """Check both global and local configuration status."""
    # Show legend at the top
    click.echo("Configuration Status Legend:")
    click.echo("🟢 Ready to use (provider authenticated/available)")
    click.echo("🟥 Needs setup (provider not authenticated/available)")
    click.echo("=" * 50)

    # Show global config first
    check_global_config()

    # Add separator
    click.echo("\n" + "=" * 50)

    # Show local config
    check_local_config()
    click.echo("=" * 50)


@config.command("check-local")
def check_local() -> None:
    """Check local .llm-orc configuration status."""
    check_local_config()


@cli.group()
def auth() -> None:
    """Authentication management commands."""
    pass


@cli.group()
def library() -> None:
    """Library management commands for browsing and copying ensembles."""
    pass


@cli.group()
def scripts() -> None:
    """Script management commands."""
    pass


@cli.group()
def artifacts() -> None:
    """Artifact management commands."""
    pass


@cli.group()
def validate() -> None:
    """Validation commands for testing ensembles."""
    pass


@cli.group()
def mcp() -> None:
    """MCP (Model Context Protocol) server commands."""
    pass


def _start_server(
    *,
    host: str,
    port: int,
    label: str,
    open_browser: bool = False,
    backend: bool = False,
    backend_port: int = 8080,
    models_max: int | None = None,
) -> None:
    """Start the llm-orc HTTP server on ``host:port``.

    Shared by the ``web`` and ``serve`` commands — both mount the
    same FastAPI app (web UI + ensemble REST API + ``/v1/...``
    OpenAI-compat surface). The two commands exist so the name
    matches the operator's mental model: ``web`` for "browser UI"
    and ``serve`` for "agentic endpoint behind an LLM client".
    """
    import logging

    import uvicorn

    from llm_orc.web.server import create_app

    # Surface llm_orc.* INFO-level logs (orchestrator runtime, tool
    # dispatch results-with-reason) to the operator terminal. Without
    # this, child loggers inherit uvicorn's WARNING root level and the
    # production dispatch logger is dormant. propagate=False insulates
    # the llm_orc surface from future uvicorn config changes.
    _orc_handler = logging.StreamHandler(sys.stderr)
    _orc_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    _orc_logger = logging.getLogger("llm_orc")
    _orc_logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) for h in _orc_logger.handlers):
        _orc_logger.addHandler(_orc_handler)
    _orc_logger.propagate = False

    url = f"http://{host}:{port}"

    if host == "0.0.0.0":  # noqa: S104 - operator opt-in
        click.echo(
            "WARNING: Binding to 0.0.0.0 exposes the server to your network",
            err=True,
        )

    click.echo(f"Starting llm-orc {label} at {url}", err=True)
    click.echo("Press Ctrl+C to stop", err=True)

    if open_browser:
        import threading
        import webbrowser

        def open_browser_delayed() -> None:
            import time

            time.sleep(1)
            webbrowser.open(url)

        threading.Thread(target=open_browser_delayed, daemon=True).start()

    supervisor = None
    if backend:
        # llm-orc owns the local inference process (#90): render the
        # router preset from the profiles, start it, and point the model
        # factory at it for the life of this serve.
        import os

        from llm_orc.core.config.config_manager import ConfigurationManager
        from llm_orc.providers import llama_server

        try:
            supervisor = llama_server.start_router_from_config(
                ConfigurationManager(),
                port=backend_port,
                models_max=(
                    models_max
                    if models_max is not None
                    else llama_server.DEFAULT_MODELS_MAX
                ),
            )
        except RuntimeError as e:
            raise click.ClickException(str(e)) from e
        os.environ.setdefault("LLAMA_SERVER_URL", supervisor.base_url)
        llama_server.install_signal_stop(supervisor)
        click.echo(f"llama-server router at {supervisor.base_url}", err=True)

    app = create_app()
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        if supervisor is not None:
            supervisor.stop()


@cli.command()
@click.option("--port", default=8765, help="Port to run the web server on")
@click.option(
    "--host",
    default="127.0.0.1",
    help="Host to bind to (use 0.0.0.0 for network access)",
)
@click.option("--open", "open_browser", is_flag=True, help="Open browser automatically")
def web(port: int, host: str, open_browser: bool) -> None:
    """Start the web UI server for ensemble management.

    Provides a browser-based interface for:
    - Browsing and managing ensembles
    - Executing ensembles with real-time output
    - Viewing execution artifacts and metrics
    - Managing model profiles and scripts

    The same server exposes the OpenAI-compatible ``/v1/...`` surface
    that agentic coding tools (OpenCode, Roo Code, Cline, etc.)
    consume. If you only need the agentic endpoint, ``llm-orc serve``
    is a drop-in alternative that starts the same app without the
    UI-oriented framing in the CLI output.
    """
    _start_server(host=host, port=port, label="web UI", open_browser=open_browser)


@cli.command()
@click.option("--port", default=8765, help="Port to run the server on")
@click.option(
    "--host",
    default="127.0.0.1",
    help="Host to bind to (use 0.0.0.0 for network access)",
)
@click.option(
    "--backend/--no-backend",
    default=True,
    help="Own a llama-server router for the local model tiers (default: on)",
)
@click.option("--backend-port", default=8080, help="Port for the llama-server router")
@click.option(
    "--models-max",
    default=None,
    type=int,
    help="Models resident at once in the router (default: 1)",
)
@click.option(
    "--state-dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help=(
        "Where artifacts, the turn trace and the router preset are written "
        "(default: the project's .llm-orc, else $XDG_STATE_HOME/llm-orc)"
    ),
)
def serve(
    port: int,
    host: str,
    backend: bool,
    backend_port: int,
    models_max: int | None,
    state_dir: Path | None,
) -> None:
    """Start the agentic serving layer for LLM-client consumption.

    Exposes the OpenAI-compatible ``/v1/models`` and
    ``/v1/chat/completions`` endpoints (plus the ensemble management
    REST API) on ``host:port`` so agentic coding tools (OpenCode,
    Roo Code, Cline, etc.) can consume llm-orc as a backend.

    The underlying app is identical to ``llm-orc web`` — this command
    exists so the name matches the agentic-serving use case. Use
    ``web`` when you also want the browser UI; use ``serve`` when you
    are deploying behind an HTTP LLM client.

    ``--state-dir`` overrides where runtime state is written;
    ``LLM_ORC_STATE_DIR`` is the same setting as an environment variable.
    """
    if state_dir is not None:
        os.environ["LLM_ORC_STATE_DIR"] = str(state_dir)
    _start_server(
        host=host,
        port=port,
        label="agentic serving layer",
        backend=backend,
        backend_port=backend_port,
        models_max=models_max,
    )


@mcp.command("serve")
@click.option(
    "--transport",
    type=click.Choice(["stdio", "http"]),
    default="stdio",
    help="Transport type (stdio for MCP clients, http for debugging)",
)
@click.option("--port", default=8080, help="Port for HTTP transport")
def mcp_serve(transport: str, port: int) -> None:
    """Start the MCP server exposing all ensembles.

    Uses the MCPServer with full resource and tool support.
    Default transport is stdio for MCP client compatibility.
    """
    import signal

    from llm_orc.mcp.server import MCPServer

    def handle_shutdown(_signum: int, _frame: object) -> None:
        """Handle shutdown signals gracefully."""
        click.echo("\nShutting down MCP server...", err=True)
        sys.exit(0)

    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    # Only stdio relays (``remote``): it has one local client. A network
    # port has any number of clients, and a serve is not a relay.
    server = MCPServer(relay=transport == "stdio")

    if transport == "stdio":
        # Minimal output for stdio - it's typically auto-spawned by MCP clients
        # and the output goes to their logs, not a user terminal
        click.echo("llm-orc MCP server ready", err=True)
        try:
            server.run()
        except KeyboardInterrupt:
            click.echo("Shutting down", err=True)
    else:
        # Detailed output for HTTP - user is manually running for web UI or debugging
        click.echo(f"MCP server ready at http://localhost:{port}/mcp/", err=True)
        click.echo("", err=True)
        click.echo("Endpoints:", err=True)
        click.echo(f"  SSE stream: http://localhost:{port}/mcp/sse", err=True)
        click.echo(f"  Messages:   http://localhost:{port}/mcp/messages", err=True)
        click.echo("", err=True)
        click.echo("Press Ctrl+C to stop", err=True)
        try:
            server.run(transport="http", port=port)
        except KeyboardInterrupt:
            click.echo("\nShutting down MCP server...", err=True)


@scripts.command("list")
@click.option(
    "--format",
    "format_type",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format",
)
def scripts_list(format_type: str) -> None:
    """List available scripts."""
    from llm_orc.cli_commands import scripts_list_command

    scripts_list_command(format_type)


@scripts.command("show")
@click.argument("name")
def scripts_show(name: str) -> None:
    """Show script documentation."""
    from llm_orc.cli_commands import scripts_show_command

    scripts_show_command(name)


@scripts.command("test")
@click.argument("name")
@click.option("--parameters", help="JSON parameters for the script")
def scripts_test(name: str, parameters: str | None) -> None:
    """Test script with parameters."""
    from llm_orc.cli_commands import scripts_test_command

    scripts_test_command(name, parameters)


@artifacts.command("list")
@click.option(
    "--format",
    "format_type",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format",
)
def artifacts_list(format_type: str) -> None:
    """List execution artifacts."""
    from llm_orc.cli_commands import artifacts_list_command

    artifacts_list_command(format_type)


@artifacts.command("show")
@click.argument("name")
@click.option(
    "--format",
    "format_type",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format",
)
@click.option("--execution", help="Specific execution timestamp")
def artifacts_show(name: str, format_type: str, execution: str | None) -> None:
    """Show a run: a run's id, or an ensemble's name for its newest."""
    from llm_orc.cli_commands import artifacts_show_command

    artifacts_show_command(name, format_type, execution)


@validate.command()
@click.argument("ensemble_name", shell_complete=complete_ensemble_names)
@click.option("--verbose", is_flag=True, help="Show detailed validation output")
@click.option(
    "--config-dir",
    default=None,
    help=(
        "Directory of ensemble files, or a config directory with an "
        "ensembles/ subdirectory (that subdirectory is scanned)"
    ),
)
@_bind_and_pull_options
def run(
    ensemble_name: str,
    verbose: bool,
    config_dir: str | None,
    bind: dict[str, str],
    pull: bool,
) -> None:
    """Validate a single ensemble."""
    validate_ensemble(ensemble_name, verbose, config_dir, bind, pull)


@validate.command()
@click.option(
    "--category",
    required=True,
    help="Validation category (primitive, integration, etc.)",
)
@click.option("--verbose", is_flag=True, help="Show detailed validation output")
def category(category: str, verbose: bool) -> None:
    """Validate ensembles by category."""
    validate_ensemble_category(category, verbose)


@validate.command("all")
@click.option("--verbose", is_flag=True, help="Show detailed validation output")
def validate_all_command(verbose: bool) -> None:
    """Validate all validation ensembles."""
    validate_all_ensembles(verbose)


@library.command()
@click.argument("category", required=False)
def browse(category: str | None) -> None:
    """Browse available ensembles by category."""
    browse_library(category)


@library.command()
@click.argument("ensemble_path", shell_complete=complete_library_ensemble_paths)
@click.option(
    "--global", "is_global", is_flag=True, help="Copy to global config instead of local"
)
def copy(ensemble_path: str, is_global: bool) -> None:
    """Copy an ensemble from the library to your config."""
    copy_ensemble(ensemble_path, is_global)


@library.command()
def categories() -> None:
    """List all available ensemble categories."""
    list_categories()


@library.command()
@click.argument("ensemble_path", shell_complete=complete_library_ensemble_paths)
def show(ensemble_path: str) -> None:
    """Show detailed information about an ensemble."""
    show_ensemble_info(ensemble_path)


@auth.command("add")
@click.argument("provider", shell_complete=complete_providers)
@click.option("--api-key", help="API key for the provider")
@click.option("--client-id", help="OAuth client ID")
@click.option("--client-secret", help="OAuth client secret")
def auth_add(
    provider: str,
    api_key: str | None,
    client_id: str | None,
    client_secret: str | None,
) -> None:
    """Add authentication for a provider (API key or OAuth)."""
    add_auth_provider(provider, api_key, client_id, client_secret)


@auth.command("list")
@click.option(
    "--interactive", "-i", is_flag=True, help="Show interactive menu with actions"
)
@click.option(
    "--verify",
    is_flag=True,
    help="Ask each cloud provider whether its stored key works (one request each)",
)
def auth_list(interactive: bool, verify: bool) -> None:
    """List configured authentication providers."""
    list_auth_providers(interactive, verify)


@auth.command("remove")
@click.argument("provider", shell_complete=complete_providers)
def auth_remove(provider: str) -> None:
    """Remove authentication for a provider."""
    remove_auth_provider(provider)


@auth.command("setup")
def auth_setup_command() -> None:
    """Interactive setup wizard for authentication."""
    auth_setup()


@auth.command("logout")
@click.argument("provider", required=False, shell_complete=complete_providers)
@click.option(
    "--all", "logout_all", is_flag=True, help="Logout from all OAuth providers"
)
def auth_logout(provider: str | None, logout_all: bool) -> None:
    """Logout from OAuth providers (revokes tokens and removes credentials)."""
    logout_oauth_providers(provider, logout_all)


@auth.command("test-refresh")
@click.argument("provider", shell_complete=complete_providers)
def auth_test_refresh(provider: str) -> None:
    """Test OAuth token refresh for a provider."""
    test_token_refresh(provider)


# Help command that shows main help with aliases
@cli.command()
def help_command() -> None:
    """Show help for llm-orc commands."""
    ctx = click.get_current_context()
    if not ctx.parent:
        click.echo("Help not available")
        return

    # Custom help that shows aliases alongside commands
    click.echo("Usage: llm-orc [OPTIONS] COMMAND [ARGS]...")
    click.echo()
    click.echo("  LLM Orchestra - Multi-agent LLM communication system.")
    click.echo()
    click.echo("Options:")
    click.echo("  --version  Show the version and exit.")
    click.echo("  --help     Show this message and exit.")
    click.echo()
    click.echo("Commands:")

    # Command mappings with their aliases
    commands_with_aliases = [
        ("artifacts", "ar", "Artifact management commands."),
        ("auth", "a", "Authentication management commands."),
        ("config", "c", "Configuration management commands."),
        ("help", "h", "Show help for llm-orc commands."),
        ("invoke", "i", "Invoke an ensemble of agents."),
        (
            "library",
            "l",
            "Library management commands for browsing and copying ensembles.",
        ),
        ("list-ensembles", "le", "List available ensembles."),
        (
            "list-profiles",
            "lp",
            "List available model profiles with their provider/model...",
        ),
        ("scripts", "sc", "Script management commands."),
    ]

    for cmd, alias, desc in commands_with_aliases:
        click.echo(f"  {cmd:<15} ({alias:<2}) {desc}")

    click.echo()
    click.echo("Remotes: run an ensemble on another llm-orc serve.")
    click.echo("Name remotes under 'remotes:' in the global config.yaml, then:")
    click.echo("  llm-orc remotes                                  list and probe")
    click.echo(
        "  llm-orc invoke NAME --remote remote-host --preflight  check, run nothing"
    )
    click.echo("  llm-orc invoke NAME --remote remote-host         run")
    click.echo("The MCP tools are list_remotes, check_ensemble_runnable and invoke.")
    click.echo()
    click.echo("You can use either the full command name or its alias.")
    click.echo(
        "Example: 'llm-orc invoke simple \"test\"' or 'llm-orc i simple \"test\"'"
    )


# Add command shortcuts for all top-level commands
cli.add_command(invoke, name="i")
cli.add_command(auth, name="a")
cli.add_command(config, name="c")
cli.add_command(library, name="l")
cli.add_command(scripts, name="sc")
cli.add_command(artifacts, name="ar")
cli.add_command(list_ensembles, name="le")
cli.add_command(list_profiles, name="lp")
cli.add_command(mcp, name="m")
cli.add_command(web, name="w")
cli.add_command(help_command, name="help")
cli.add_command(help_command, name="h")


if __name__ == "__main__":
    cli()
