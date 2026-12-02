"""Shared helpers for tests of the model node memo: a sampled stub model."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import yaml

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.execution.effects import EffectContext
from llm_orc.core.execution.ensemble_execution import EnsembleExecutor
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.core.execution.memo import MemoContext
from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from llm_orc.schemas.agent_config import AgentConfig
from tests.unit.core.execution.effect_helpers import load


@dataclass
class Sampler:
    """A stand-in for every model call: a new value each time, and a count.

    ``seen`` holds the (node name, input) of each call, so a test can tell
    which node ran. ``fail`` makes the next calls raise instead. ``reply`` fixes
    the text and ``substituted`` the flag. Each call reports 10 tokens (a
    prompt of 123, a reply of 7) through its model instance, as a real call would.
    """

    delay: float = 0.0
    fail: bool = False
    reply: str | None = None
    substituted: bool = False
    finish_reason: str | None = None
    seen: list[tuple[str, str]] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.seen)

    async def execute(
        self, config: AgentConfig, input_data: str
    ) -> tuple[str, Any, bool]:
        self.seen.append((config.name, input_data))
        n = len(self.seen)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("the model is down")
        model = Mock()
        usage: dict[str, Any] = {
            "total_tokens": 10,
            "prompt_eval_count": 123,
            "eval_count": 7,
        }
        if self.finish_reason is not None:
            usage["finish_reason"] = self.finish_reason
        model.get_last_usage.return_value = usage
        reply = f"sample-{n}" if self.reply is None else self.reply
        return reply, model, self.substituted


def seat_ensemble(
    *, up: str = "one", prompt: str = "answer", profile: str = "p", **seat: Any
) -> dict[str, Any]:
    """up (script) -> seat (model node) -> after (script)."""
    return {
        "name": "memo-test",
        "description": "a model node between scripts",
        "agents": [
            {"name": "up", "script": f"echo {up}"},
            {
                "name": "seat",
                "model_profile": profile,
                "system_prompt": prompt,
                "depends_on": ["up"],
                **seat,
            },
            {"name": "after", "script": "echo after", "depends_on": ["seat"]},
        ],
    }


@contextmanager
def _events_into(
    events: list[tuple[str, dict[str, Any]]] | None,
) -> Iterator[None]:
    if events is None:
        yield
        return
    with patch.object(
        EnsembleExecutor,
        "_emit_performance_event",
        lambda _self, kind, data: events.append((kind, data)),
    ):
        yield


async def _execute(
    ensemble: dict[str, Any],
    memo: MemoContext | None,
    effects: EffectContext | None,
    project_dir: Path | None,
    sink: Any,
) -> dict[str, Any]:
    config = load(ensemble)
    manager = (
        ConfigurationManager(project_dir=project_dir, provision=False)
        if project_dir is not None and (project_dir / ".llm-orc").exists()
        else None
    )
    executor: EnsembleExecutor = ExecutorFactory.create_root_executor(
        project_dir=project_dir, config_manager=manager
    )
    if memo is not None:
        executor.attach_memo_context(memo)
    if effects is not None:
        executor.attach_effect_context(effects)
    if sink is not None:
        executor.attach_node_sink(sink)
    artifacts = Mock()
    artifacts.save_execution_results = Mock()
    with patch.object(executor, "_artifact_manager", artifacts):
        result: dict[str, Any] = await executor.execute(config, "go")
    return result


async def run_memo(
    ensemble: dict[str, Any],
    sampler: Sampler,
    memo: MemoContext | None,
    *,
    effects: EffectContext | None = None,
    project_dir: Path | None = None,
    events: list[tuple[str, dict[str, Any]]] | None = None,
    sink: Any = None,
) -> dict[str, Any]:
    """One run of ``ensemble`` with every model call going to ``sampler``."""
    with (
        _events_into(events),
        patch.object(LlmAgentRunner, "execute", sampler.execute),
    ):
        return await _execute(ensemble, memo, effects, project_dir, sink)


async def run_together(
    ensemble: dict[str, Any],
    sampler: Sampler,
    memo: MemoContext,
    runs: int,
    *,
    events: list[tuple[str, dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """``runs`` runs of one scope at once (the patches are made once)."""
    with (
        _events_into(events),
        patch.object(LlmAgentRunner, "execute", sampler.execute),
    ):
        return list(
            await asyncio.gather(
                *(_execute(ensemble, memo, None, None, None) for _ in range(runs))
            )
        )


def write_profiles(project: Path, profiles: dict[str, dict[str, Any]]) -> Path:
    """A project directory whose config holds ``profiles`` (written fresh, so
    a second call is an edit of the profiles between runs)."""
    config = project / ".llm-orc" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump({"model_profiles": profiles}))
    return project


def response_of(result: dict[str, Any], name: str = "seat") -> Any:
    return result["results"][name]["response"]
