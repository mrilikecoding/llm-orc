"""Phase-layer dispatch target resolution (control-flow primitive).

Sibling to the guard partition. Where the guard decides *whether* a node runs,
the dispatch resolver decides *which* ensemble a dynamic-dispatch node runs: it
resolves the node's ``dispatch`` ``${dep.field}`` reference against accumulated
upstream results (the same resolution the guard uses) and records the resolved
ensemble name on a runtime copy of the config. Deterministic, no model
involvement. The runner reads ``dispatch_resolved`` and executes it.
"""

from __future__ import annotations

from typing import Any

from llm_orc.core.execution.phases.reference import resolve_reference
from llm_orc.schemas.agent_config import (
    AgentConfig,
    ClientEffectAgentConfig,
    DynamicDispatchAgentConfig,
)


class DispatchResolver:
    """Resolves dynamic-dispatch targets from accumulated upstream results."""

    def resolve_targets(
        self, phase_agents: list[AgentConfig], results_dict: dict[str, Any]
    ) -> list[AgentConfig]:
        """Return the phase agents with each dispatch target resolved.

        Dispatch nodes are replaced with a runtime copy carrying the resolved
        ensemble name (``dispatch_resolved``); other agents pass through
        unchanged. A client-effect node likewise gets a runtime copy with its
        ``command`` and ``args`` resolved (a literal passes through). The
        originals are not mutated.
        """
        resolved: list[AgentConfig] = []
        for agent in phase_agents:
            if isinstance(agent, DynamicDispatchAgentConfig):
                target = resolve_reference(agent.dispatch, results_dict)
                resolved.append(agent.model_copy(update={"dispatch_resolved": target}))
            elif isinstance(agent, ClientEffectAgentConfig):
                resolved.append(
                    agent.model_copy(update=_effect_update(agent, results_dict))
                )
            else:
                resolved.append(agent)
        return resolved


def _effect_update(
    agent: ClientEffectAgentConfig, results_dict: dict[str, Any]
) -> dict[str, Any]:
    args = agent.args
    if isinstance(args, str):
        args = resolve_reference(args, results_dict)
    return {
        "command_resolved": resolve_reference(agent.command, results_dict),
        "args_resolved": args,
    }
