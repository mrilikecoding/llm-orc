"""The ``llm-orc library`` commands: each asks the service and prints the answer."""

import asyncio
from collections.abc import Coroutine
from pathlib import Path, PurePosixPath
from typing import Any

import click

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.services.handlers.library_handler import LibraryFileExistsError
from llm_orc.services.orchestra_service import OrchestraService


def library_service() -> OrchestraService:
    """A service for looking: building it writes nothing."""
    return OrchestraService(config_manager=ConfigurationManager(provision=False))


def _ask(request: Coroutine[Any, Any, dict[str, Any]]) -> dict[str, Any]:
    try:
        return asyncio.run(request)
    except LibraryFileExistsError:
        raise
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error


def _say_if_empty(listing: dict[str, Any]) -> bool:
    if listing["categories"] or listing["uncategorized"]:
        return False
    click.echo(f"The library at {listing['library']} is empty: it has no ensembles.")
    return True


def browse_library(category: str | None = None) -> None:
    """Print the categories, or the ensembles in one."""
    service = library_service()
    if category is None:
        _print_category_names(_ask(service.library_categories({})))
        return

    arguments = {"type": "ensembles", "category": category}
    ensembles = _ask(service.library_browse(arguments))["ensembles"]
    if not ensembles:
        listing = _ask(service.library_categories({}))
        if not _say_if_empty(listing):
            names = ", ".join(entry["name"] for entry in listing["categories"])
            click.echo(f"No ensembles found in category: {category}")
            click.echo(f"Categories: {names}")
        return

    click.echo(f"Ensembles in {category}:")
    click.echo()
    folder = PurePosixPath("ensembles", category)
    for ensemble in ensembles:
        typed = PurePosixPath(ensemble["source"]).relative_to(folder)
        click.echo(f"  {typed.with_suffix('')}")
        click.echo(f"    {ensemble['description']}")
        click.echo()


def _print_category_names(listing: dict[str, Any]) -> None:
    if _say_if_empty(listing):
        return
    click.echo("Available ensemble categories:")
    click.echo()
    for entry in listing["categories"]:
        click.echo(f"  {entry['name']}")
    click.echo()
    click.echo("Use 'llm-orc library browse <category>' to see ensembles in a category")
    if listing["uncategorized"]:
        click.echo(
            f"{listing['uncategorized']} more directly under ensembles/, "
            "in no category."
        )


def list_categories() -> None:
    """Print the categories with their descriptions."""
    listing = _ask(library_service().library_categories({}))
    if _say_if_empty(listing):
        return
    click.echo("Available ensemble categories:")
    click.echo()
    for entry in listing["categories"]:
        line = f"  {entry['name']:<20} {entry['description'] or ''}"
        click.echo(line.rstrip())
    click.echo()


def copy_ensemble(ensemble_path: str, is_global: bool = False) -> None:
    """Copy a library ensemble, asking before overwriting one."""
    service = library_service()
    arguments = {
        "source": f"ensembles/{ensemble_path}",
        "scope": "global" if is_global else "project",
        "new_project": str(Path.cwd()),
        "ensemble_only": True,
    }
    try:
        result = _ask(service.library_copy(arguments))
    except LibraryFileExistsError as exists:
        if not click.confirm(f"Ensemble '{exists.name}' already exists. Overwrite?"):
            click.echo("Copy cancelled.")
            return
        result = _ask(service.library_copy({**arguments, "overwrite": True}))

    target = Path(result["destination"])
    location = "global" if is_global else "local"
    click.echo(f"Copied {target.stem} to {location} config ({target})")


def show_ensemble_info(ensemble_path: str) -> None:
    """Print one library ensemble."""
    source = f"ensembles/{ensemble_path}"
    ensemble = _ask(library_service().library_show({"source": source}))["ensemble"]
    agents = ensemble.get("agents") or []

    click.echo(f"📋 Ensemble: {ensemble.get('name', 'Unknown')}")
    click.echo(
        f"📝 Description: {ensemble.get('description', 'No description available')}"
    )
    click.echo(f"👥 Agents: {len(agents)}")
    click.echo()

    click.echo("🤖 Model Profiles:")
    for profile in sorted({a.get("model_profile", "default") for a in agents}):
        click.echo(f"  • {profile}")
    click.echo()

    _print_agents(agents)
    _print_execution_flow(agents)
    click.echo()


def _dependency_names(depends_on: Any) -> str:
    """``depends_on`` is a name, or a list of names or of mappings."""
    entries = depends_on if isinstance(depends_on, list) else [depends_on]
    return ", ".join(
        str(entry.get("agent_name") if isinstance(entry, dict) else entry)
        for entry in entries
    )


def _print_agents(agents: list[dict[str, Any]]) -> None:
    click.echo("👤 Agent Details:")
    for agent in agents:
        profile = agent.get("model_profile", "default")
        click.echo(f"  • {agent.get('name', 'unnamed')} ({profile})")
        if "depends_on" in agent:
            click.echo(f"    ↳ depends on: {_dependency_names(agent['depends_on'])}")
        if "output_format" in agent:
            click.echo(f"    ↳ output format: {agent['output_format']}")


def _print_execution_flow(agents: list[dict[str, Any]]) -> None:
    if not any(agent.get("depends_on") for agent in agents):
        return

    click.echo()
    click.echo("🔄 Execution Flow:")
    for label, dependent in (("1. Parallel", False), ("2. Sequential", True)):
        names = [
            str(agent.get("name", "unnamed"))
            for agent in agents
            if ("depends_on" in agent) is dependent
        ]
        if names:
            click.echo(f"  {label}: {', '.join(names)}")
