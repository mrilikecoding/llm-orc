"""Loop agent runner — re-runs a body ensemble under a bound (ADR control-flow).

Mirrors EnsembleAgentRunner: resolve the body ensemble, run it once per
iteration via a child executor, and drive LoopController until the `until`
predicate holds over the body's terminal output or the iteration bound trips.
`until`/`carry` are evaluated against the body output dict via the shared
predicate grammar.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from llm_orc.core.config.ensemble_config import EnsembleConfig
from llm_orc.core.execution.loop_records import LoopRecorder
from llm_orc.core.execution.phases import predicate
from llm_orc.core.execution.phases.loop_controller import (
    Carry,
    LoopController,
    Predicate,
)
from llm_orc.core.execution.utils import terminal_failure_summary
from llm_orc.models.base import ModelInterface
from llm_orc.schemas.agent_config import ClientEffectAgentConfig, LoopAgentConfig

if TYPE_CHECKING:
    from llm_orc.core.execution.ensemble_execution import EnsembleExecutor

ResolveEnsembleFn = Callable[[str], EnsembleConfig]
_OUT_REF = re.compile(r"^\$\{([^}]+)\}$")
logger = logging.getLogger(__name__)


class LoopAgentRunner:
    """Runs loop agents by re-executing a body ensemble under a bound."""

    def __init__(
        self,
        ensemble_loader: ResolveEnsembleFn | None = None,
        parent_executor: EnsembleExecutor | None = None,
        controller: LoopController | None = None,
        current_depth: int = 0,
        depth_limit: int = 5,
    ) -> None:
        self._resolve = ensemble_loader
        self._parent = parent_executor
        self._controller = controller or LoopController()
        self._current_depth = current_depth
        self._depth_limit = depth_limit
        self._recorder: LoopRecorder | None = None

    def attach_recorder(self, recorder: LoopRecorder | None) -> None:
        """Keep each iteration's node results in ``recorder`` (#183). A side
        channel: the response, the carry and the next input never read it."""
        self._recorder = recorder

    async def execute(
        self,
        agent_config: LoopAgentConfig,
        input_data: str,
    ) -> tuple[str, ModelInterface | None, bool]:
        """Run the loop and return its outcome as a JSON response."""
        child_depth = self._current_depth + 1
        if child_depth > self._depth_limit:
            msg = (
                f"Ensemble nesting depth limit exceeded: "
                f"depth {child_depth} > limit {self._depth_limit}"
            )
            raise RuntimeError(msg)
        if self._resolve is None or self._parent is None:
            msg = "LoopAgentRunner not configured"
            raise RuntimeError(msg)

        spec = agent_config.loop
        body_config = self._resolve(spec.body)
        parent = self._parent
        self._refuse_effects(spec.body, body_config)

        last_child_result: dict[str, Any] = {}
        iteration_failures: list[dict[str, Any]] = []
        iteration_count = 0

        async def body_executor(inp: str) -> dict[str, Any]:
            nonlocal last_child_result, iteration_count
            iteration_count += 1
            child = parent.create_child_executor(
                depth=child_depth, path=(agent_config.name, iteration_count)
            )
            child_result = await child.execute(body_config, inp)
            iteration_failure = terminal_failure_summary(
                body_config.agents, child_result.get("results", {})
            )
            if iteration_failure is not None:
                iteration_failures.append(
                    {"iteration": iteration_count, "error": iteration_failure}
                )
            last_child_result = child_result
            if self._recorder is not None:
                # a side channel: a recording error never changes the run
                try:
                    self._recorder.record(
                        agent_config.name,
                        iteration_count,
                        child_result.get("results", {}),
                    )
                except Exception:
                    logger.warning(
                        "Failed to record loop %r iteration %d",
                        agent_config.name,
                        iteration_count,
                        exc_info=True,
                    )
            return self._terminal_output(child_result)

        outcome = await self._controller.run(
            body_executor,
            self._compile_until(spec.until),
            spec.max_iterations,
            self._compile_carry(spec.carry),
            input_data,
        )

        failure = terminal_failure_summary(
            body_config.agents, last_child_result.get("results", {})
        )
        if failure is not None:
            raise RuntimeError(
                f"Loop body '{spec.body}' produced no successful terminal "
                f"agent on its final iteration ({failure})"
            )

        # Round-4 lead decision: has_errors reflects the FINAL iteration
        # only — earlier iterations are retry attempts the loop exists to
        # absorb, so a turn that succeeds on retry must not report error.
        # Their blocking outcomes are never dropped, though: anything
        # recorded above for an iteration before this last one survives
        # on the result as iteration_failures (the final iteration's own
        # failure, if any, already raised above instead of landing here).
        prior_failures = [
            entry
            for entry in iteration_failures
            if entry["iteration"] != outcome.iterations
        ]

        response: dict[str, Any] = {
            "output": outcome.output,
            "iterations": outcome.iterations,
            "terminated": outcome.terminated,
            # addendum 2026-09-23: the FINAL iteration's own has_errors,
            # so a parent's has_errors aggregation (outcome.
            # child_has_errors) sees a subtree failure inside the loop
            # body even when the body's terminal itself succeeded on
            # that iteration.
            "has_errors": bool(last_child_result.get("has_errors")),
        }
        if prior_failures:
            response["iteration_failures"] = prior_failures

        return (json.dumps(response), None, False)

    @staticmethod
    def _refuse_effects(body: str, body_config: EnsembleConfig) -> None:
        for body_agent in body_config.agents:
            if isinstance(body_agent, ClientEffectAgentConfig):
                msg = (
                    f"Loop body '{body}' holds client effect "
                    f"'{body_agent.name}': effects in a loop are not supported yet"
                )
                raise RuntimeError(msg)

    @staticmethod
    def _terminal_output(child_result: dict[str, Any]) -> dict[str, Any]:
        deliverable = child_result.get("deliverable")
        if deliverable is None:
            return {}
        try:
            parsed = json.loads(deliverable)
        except (json.JSONDecodeError, TypeError):
            return {"value": deliverable}
        return parsed if isinstance(parsed, dict) else {"value": parsed}

    def _compile_until(self, until: str) -> Predicate:
        return lambda output: predicate.evaluate(
            until, lambda token: self._resolve_output(token, output)
        )

    def _compile_carry(self, carry: str | None) -> Carry | None:
        if carry is None:
            return None

        def _carry(output: dict[str, Any]) -> str | None:
            value = self._resolve_output(carry, output)
            return None if value is None else self._stringify(value)

        return _carry

    @staticmethod
    def _resolve_output(token: str, output: dict[str, Any]) -> Any:
        match = _OUT_REF.match(token)
        if not match:
            return token
        value: Any = output
        for part in match.group(1).split("."):
            value = value[part] if isinstance(value, dict) and part in value else None
        return value

    @staticmethod
    def _stringify(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value)
