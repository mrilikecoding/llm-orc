"""How a command asks the service and says its refusal."""

import asyncio
from collections.abc import Coroutine
from typing import Any

import click

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.services.orchestra_service import OrchestraService


def looking_service() -> OrchestraService:
    """A service for looking: building it writes nothing."""
    return OrchestraService(config_manager=ConfigurationManager(provision=False))


def ask(
    request: Coroutine[Any, Any, dict[str, Any]],
    passing: tuple[type[Exception], ...] = (),
) -> dict[str, Any]:
    """The service's answer, its refusal as the command's. The errors in
    ``passing`` are raised as they are."""
    try:
        return asyncio.run(request)
    except passing:
        raise
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
