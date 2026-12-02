"""The memo's walk of a node's fallback profiles follows the factory's.

The memo keys a node on the contents of every profile that can answer for it,
so the names it collects must be the ones ``ModelFactory.iter_fallback_chain``
would try, in order. The factory is driven with its profile loader stubbed to
record each name it is asked for; a change to the factory's walk fails here.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from llm_orc.core.models.model_factory import ModelFactory
from llm_orc.schemas.agent_config import LlmAgentConfig


def _profiles(**chain: str | None) -> dict[str, dict[str, Any]]:
    """Profiles ``name -> fallback name``; a fallback that is not itself a
    key is a missing profile."""
    out: dict[str, dict[str, Any]] = {}
    for name, fallback in chain.items():
        profile: dict[str, Any] = {"model": f"m-{name}", "provider": "mock"}
        if fallback:
            profile["fallback_model_profile"] = fallback
        out[name] = profile
    return out


LAYOUTS = [
    pytest.param(_profiles(p="a", a="b", b=None), "a", id="agent-on-chain"),
    pytest.param(_profiles(p="a", a=None, x=None), "x", id="agent-off-chain"),
    pytest.param(_profiles(p="a", a="b", b="c", c=None), None, id="three-hops"),
    pytest.param(_profiles(p="a", a="p"), None, id="cycle"),
    pytest.param(_profiles(p="p"), None, id="self-loop"),
    pytest.param(_profiles(p="ghost"), None, id="missing-hop"),
    pytest.param(_profiles(p=None), "ghost", id="agent-hop-missing"),
    pytest.param(_profiles(p=None), None, id="no-fallback"),
]


async def _factory_tries(
    profiles: dict[str, dict[str, Any]], agent_fallback: str | None
) -> list[str]:
    manager = Mock()
    manager.get_model_profile.side_effect = profiles.get
    factory = ModelFactory(manager, Mock())
    tried: list[str] = []

    async def load(name: str, **_: Any) -> Any:
        tried.append(name)
        if name not in profiles:
            raise ValueError(f"no profile {name}")
        return Mock()

    factory._load_profile = load  # type: ignore[assignment]
    try:
        async for _ in factory.iter_fallback_chain(
            original_profile="p", agent_fallback_profile=agent_fallback
        ):
            pass
    except ValueError as error:
        # a cycle: the factory raises once it comes back to a profile it has
        # visited, after trying every name the memo walk lists
        if "Cycle" not in str(error):
            raise
    return tried


def _memo_walk(profiles: dict[str, dict[str, Any]], agent_fallback: str | None) -> Any:
    manager = Mock()
    manager.get_model_profile.side_effect = profiles.get
    runner = LlmAgentRunner(Mock(), manager, Mock(), Mock(), Mock())
    agent = LlmAgentConfig(
        name="seat", model_profile="p", fallback_model_profile=agent_fallback
    )
    return runner._fallback_names(agent)


@pytest.mark.asyncio
@pytest.mark.parametrize(("profiles", "agent_fallback"), LAYOUTS)
async def test_the_memo_lists_the_profiles_the_factory_tries_in_order(
    profiles: dict[str, dict[str, Any]], agent_fallback: str | None
) -> None:
    assert _memo_walk(profiles, agent_fallback) == await _factory_tries(
        profiles, agent_fallback
    )
