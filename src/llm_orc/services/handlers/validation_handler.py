"""Validation handler for MCP server."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from llm_orc.core.config.ensemble_config import (
    EnsembleConfig,
    EnsembleLoader,
    assert_no_cycles,
    validate_ensemble_reference_graph,
)
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.mcp.utils import get_agent_attr as _get_agent_attr
from llm_orc.services.handlers.bundle_store import not_a_tier_ensemble
from llm_orc.services.handlers.run_preparation import not_loadable_reason


def _is_non_llm_agent(agent: Any) -> bool:
    """Check if agent does not require a model profile.

    Script, ensemble-reference, loop, dynamic-dispatch, and client-effect
    agents do not use LLM inference and therefore do not need model_profile.
    """
    return (
        _get_agent_attr(agent, "type") == "script"
        or _get_agent_attr(agent, "script") is not None
        or _get_agent_attr(agent, "ensemble") is not None
        or _get_agent_attr(agent, "loop") is not None
        or _get_agent_attr(agent, "dispatch") is not None
        or _get_agent_attr(agent, "client") is not None
    )


class ValidationHandler:
    """Handles ensemble validation operations."""

    def __init__(
        self,
        config_manager: Any,
        find_ensemble: Callable[[str], EnsembleConfig | None],
        get_all_profiles_fn: Callable[[], dict[str, dict[str, Any]]],
        *,
        is_bundle: Callable[[str], bool] | None = None,
        ensemble_loader: EnsembleLoader | None = None,
    ) -> None:
        self._config_manager = config_manager
        self._ensemble_loader = ensemble_loader
        self._is_bundle = is_bundle or (lambda name: False)
        self._find_ensemble = find_ensemble
        self._get_all_profiles_fn = get_all_profiles_fn

    def set_project_context(self, ctx: ProjectContext) -> None:
        """Update handler to use new project context."""
        self._config_manager = ctx.config_manager

    async def validate_ensemble(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate an ensemble configuration."""
        ensemble_name = arguments.get("ensemble_name")

        if not ensemble_name:
            raise ValueError("ensemble_name is required")

        config = self._find_ensemble(ensemble_name)
        if not config:
            if self._is_bundle(ensemble_name):
                raise ValueError(not_a_tier_ensemble(ensemble_name))
            if self._ensemble_loader is not None:
                reason = not_loadable_reason(
                    self._ensemble_loader,
                    self._config_manager.get_ensembles_dirs(),
                    ensemble_name,
                )
                if reason:
                    raise ValueError(reason)
            raise ValueError(f"Ensemble not found: {ensemble_name}")

        validation_errors = self._collect_validation_errors(config)

        return {
            "valid": len(validation_errors) == 0,
            "details": {
                "errors": validation_errors,
                "agent_count": len(config.agents),
            },
        }

    def _collect_validation_errors(self, config: Any) -> list[str]:
        """Collect validation errors for an ensemble."""
        validation_errors: list[str] = []

        try:
            assert_no_cycles(config.agents)
        except ValueError as e:
            validation_errors.append(str(e))

        search_dirs = [str(p) for p in self._config_manager.get_ensembles_dirs()]
        try:
            validate_ensemble_reference_graph(config.name, config.agents, search_dirs)
        except ValueError as e:
            validation_errors.append(str(e))

        validation_errors.extend(self._validate_agent_references(config))
        validation_errors.extend(self._validate_model_profiles(config))

        return validation_errors

    def _validate_agent_references(self, config: Any) -> list[str]:
        """Validate agent dependency references."""
        errors: list[str] = []
        agent_names = {_get_agent_attr(agent, "name") for agent in config.agents}

        for agent in config.agents:
            depends_on = _get_agent_attr(agent, "depends_on") or []
            for dep in depends_on:
                if dep not in agent_names:
                    agent_name = _get_agent_attr(agent, "name")
                    errors.append(
                        f"Agent '{agent_name}' depends on unknown agent '{dep}'"
                    )

        return errors

    def _validate_model_profiles(self, config: Any) -> list[str]:
        """Validate model profiles exist and are configured."""
        errors: list[str] = []
        available_profiles = self._get_all_profiles_fn()

        for agent in config.agents:
            agent_name = _get_agent_attr(agent, "name")

            if _is_non_llm_agent(agent):
                continue

            model_profile = _get_agent_attr(agent, "model_profile")
            if not model_profile:
                errors.append(f"Agent '{agent_name}' has no model_profile configured")
                continue

            if model_profile not in available_profiles:
                errors.append(
                    f"Agent '{agent_name}' uses unknown profile '{model_profile}'"
                )
                continue

            profile_config = available_profiles[model_profile]
            provider = profile_config.get("provider")
            if not provider:
                errors.append(
                    f"Profile '{model_profile}' missing 'provider' configuration"
                )
            else:
                from llm_orc.providers.registry import (
                    provider_registry,
                )

                if not provider_registry.provider_exists(provider):
                    errors.append(
                        f"Profile '{model_profile}' uses unknown provider '{provider}'"
                    )

            if not profile_config.get("model"):
                errors.append(
                    f"Profile '{model_profile}' missing 'model' configuration"
                )

        return errors
