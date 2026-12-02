"""Agent dispatch and parallel execution for ensemble phases."""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, NamedTuple

from llm_orc.core.execution.effects import EffectPending
from llm_orc.core.execution.memo import (
    MemoContext,
    MemoEntry,
    hit_the_length_limit,
    is_storable,
    usage_facts,
)
from llm_orc.core.execution.node_events import NodeEventSink, NodePath
from llm_orc.core.execution.phases.agent_execution_coordinator import (
    AgentExecutionCoordinator,
)
from llm_orc.core.execution.phases.dependency_resolver import DependencyResolver
from llm_orc.core.execution.progress_controller import ProgressController
from llm_orc.core.execution.result_types import AgentResult
from llm_orc.core.execution.scripting.agent_runner import reports_failure
from llm_orc.core.execution.utils import resolve_agent_timeout
from llm_orc.models.base import ModelInterface
from llm_orc.schemas.agent_config import (
    AgentConfig,
    ClientEffectAgentConfig,
    DynamicDispatchAgentConfig,
    EnsembleAgentConfig,
    LlmAgentConfig,
    LoopAgentConfig,
    ScriptAgentConfig,
)

logger = logging.getLogger(__name__)

# (node path, error type) of memo keys that could not be made, per process,
# so a node that fails the same way on every run is warned about once.
_warned_memo_keys: set[tuple[str, str]] = set()


def _report(call: Callable[..., None], *args: Any) -> None:
    """Make a node-event call; a sink that raises never breaks the run."""
    try:
        call(*args)
    except Exception:
        logger.debug("node event sink raised", exc_info=True)


def _error_text(error: BaseException) -> str:
    """The exception's own words, or its type when it has none.

    ``str()`` of httpx's timeouts and of ``asyncio.TimeoutError`` is '',
    and an agent that fails with ``error: ''`` cannot be diagnosed from
    its envelope (remote host 2026-10-10)."""
    return str(error) or type(error).__name__


def _script_failure_error(response: str) -> str:
    """The error text a failed script agent's response names.

    ``reports_failure`` has already confirmed ``response`` parses to a
    dict reporting a failure; prefer its own ``error`` text
    (web_searcher's convention: ``{"error": ...}``, ADR-020), falling
    back to the raw response for a bare ``{"success": false}`` with no
    ``error`` key — never silently empty.
    """
    try:
        parsed = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return response
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if error:
            return error if isinstance(error, str) else json.dumps(error)
    return response


def _script_failure_payload(response: str) -> dict[str, Any] | None:
    """Every field alongside a failed script's own ``error``/``success``
    keys (fail-closed-composition B2) — ``stderr`` (turn_trace's
    ``_engine_failure_fields`` reads ``payload.stderr``) and producer-
    specific fields like web_searcher's ``backend``. ``AgentResult.
    to_dict`` nests this under its own ``payload`` key rather than
    merging it onto the record (addendum 2026-09-23): the fields
    returned here come straight from the script's own JSON and may
    include keys that collide with engine-owned ones (a script printing
    ``"status": "success"`` alongside a genuine failure), so they must
    never land in the same namespace as the record's real
    ``status``/``response``/``error``. ``None`` when the response
    doesn't parse to a dict, or nothing is left once ``error``/
    ``success`` are excluded.
    """
    try:
        parsed = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    payload = {k: v for k, v in parsed.items() if k not in ("error", "success")}
    return payload or None


class _Executed(NamedTuple):
    """What running a node gave: the triple the runners return, and, for a
    node answered from the memo, the facts a replay carries."""

    response: str
    model_instance: ModelInterface | None
    model_substituted: bool
    memo_hit: bool = False
    replayed_usage: dict[str, int] | None = None


# Type alias for the resolve profile callback
ResolveProfileFn = Callable[[AgentConfig], Awaitable[dict[str, Any]]]


class AgentDispatcher:
    """Dispatches and executes agents within ensemble phases.

    Handles parallel execution, monitoring, timeout management,
    and failure handling. Agent type routing remains on EnsembleExecutor
    to preserve test patchability.
    """

    def __init__(
        self,
        execution_coordinator: AgentExecutionCoordinator,
        dependency_resolver: DependencyResolver,
        progress_controller: ProgressController,
        emit_event_fn: Callable[[str, dict[str, Any]], None],
        resolve_profile_fn: ResolveProfileFn,
        performance_config: dict[str, Any],
        memo_config_fn: Callable[[AgentConfig], dict[str, Any]] | None = None,
    ) -> None:
        self._execution_coordinator = execution_coordinator
        self._dependency_resolver = dependency_resolver
        self._progress_controller = progress_controller
        self._emit_event = emit_event_fn
        self._resolve_profile = resolve_profile_fn
        self._memo_config = memo_config_fn
        self._performance_config = performance_config
        self._node_sink: NodeEventSink | None = None
        self._node_path: NodePath = ()
        self._memo: MemoContext | None = None
        self._memo_path: NodePath = ()
        max_concurrent = performance_config.get("concurrency", {}).get(
            "max_concurrent_agents", 0
        )
        self._semaphore: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_concurrent) if max_concurrent > 0 else None
        )

    async def execute_agents_in_phase(
        self,
        phase_agents: list[AgentConfig],
        phase_input: str | dict[str, str],
    ) -> dict[str, AgentResult]:
        """Execute agents in parallel within a phase."""
        if self._semaphore is not None:
            sem = self._semaphore

            async def _throttled(
                agent_config: AgentConfig,
            ) -> tuple[str, AgentResult]:
                async with sem:
                    return await self._execute_single_agent_in_phase(
                        agent_config, phase_input
                    )

            tasks = [_throttled(ac) for ac in phase_agents]
        else:
            tasks = [
                self._execute_single_agent_in_phase(agent_config, phase_input)
                for agent_config in phase_agents
            ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        phase_results: dict[str, AgentResult] = {}
        for agent_config, result in zip(phase_agents, results, strict=False):
            if isinstance(result, BaseException):
                agent_name = agent_config.name
                logger.warning(
                    "Agent %r raised unhandled exception during parallel execution: %s",
                    agent_name,
                    result,
                    exc_info=result,
                )
                phase_results[agent_name] = AgentResult(
                    status="failed",
                    error=str(result),
                )
                continue
            agent_name, agent_result = result
            phase_results[agent_name] = agent_result

        return phase_results

    def _determine_agent_type(self, agent_config: AgentConfig) -> str | None:
        """Determine agent type from configuration using isinstance."""
        if isinstance(agent_config, ScriptAgentConfig):
            return "script"
        if isinstance(agent_config, LlmAgentConfig):
            return "llm"
        if isinstance(agent_config, EnsembleAgentConfig):
            return "ensemble"
        if isinstance(agent_config, LoopAgentConfig):
            return "loop"
        if isinstance(agent_config, DynamicDispatchAgentConfig):
            return "dynamic_dispatch"
        if isinstance(agent_config, ClientEffectAgentConfig):
            return "client"
        return None

    async def _execute_single_agent_in_phase(
        self, agent_config: AgentConfig, phase_input: str | dict[str, str]
    ) -> tuple[str, AgentResult]:
        """Execute a single agent in a phase and return (name, result)."""
        agent_name = agent_config.name

        if self._dependency_resolver.is_fan_out_instance_config(agent_config):
            # The per-agent input dict is keyed by PRE-expansion agent names
            # (ensemble_execution builds it before FanOutExpander renames
            # processor -> processor[0]); the instance reads its base input
            # under fan_out_original (PR 203 round 2: it ran with "" past
            # phase 0, so the LLM frame said "Original task: " with nothing
            # after it and script payloads shipped base_input="").
            lookup_name = agent_config.fan_out_original or agent_name
            base_input = (
                phase_input
                if isinstance(phase_input, str)
                else phase_input.get(lookup_name, "")
            )
            phase_input = self._dependency_resolver.prepare_fan_out_instance_input(
                agent_config, base_input
            )

        sink = self._node_sink
        if sink is None:
            return await self._run_agent(agent_config, agent_name, phase_input)
        return await self._run_agent_reporting(
            sink, agent_config, agent_name, phase_input
        )

    def attach_node_sink(self, sink: NodeEventSink | None, path: NodePath) -> None:
        """Report each node's start and end to ``sink`` under ``path``."""
        self._node_sink = sink
        self._node_path = path

    def attach_memo(self, context: MemoContext | None, path: NodePath) -> None:
        """Keep model node results in ``context``, for nodes under ``path``."""
        self._memo = context
        self._memo_path = path

    async def _run_agent_reporting(
        self,
        sink: NodeEventSink,
        agent_config: AgentConfig,
        agent_name: str,
        phase_input: str | dict[str, str],
    ) -> tuple[str, AgentResult]:
        """``_run_agent`` with a node event at each end of it.

        The span is this node's own execution, success, failure, timeout or
        cancellation alike, so ``end`` is reported in a ``finally`` with the
        status the engine knows. A cancellation is re-raised untouched.
        """
        path = (*self._node_path, agent_name)
        started = time.monotonic()
        _report(sink.start, path)
        status = "failed"
        try:
            name, agent_result = await self._run_agent(
                agent_config, agent_name, phase_input
            )
            status = agent_result.status
            if agent_result.memo_hit:
                _report(lambda p: sink.memo_hit(p), path)
            return name, agent_result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            _report(sink.end, path, time.monotonic() - started, status)

    async def _run_agent(
        self,
        agent_config: AgentConfig,
        agent_name: str,
        phase_input: str | dict[str, str],
    ) -> tuple[str, AgentResult]:
        """Run one agent; an exception becomes its failed result, and a call
        waiting on the client its suspended one."""
        try:
            return await self._execute_agent_with_monitoring(
                agent_config, agent_name, phase_input
            )
        except EffectPending as pending:
            return await self._handle_agent_suspension(agent_config, pending)
        except Exception as e:
            return await self._handle_agent_execution_failure(agent_config, e)

    async def _execute_agent_with_monitoring(
        self,
        agent_config: AgentConfig,
        agent_name: str,
        phase_input: str | dict[str, str],
    ) -> tuple[str, AgentResult]:
        """Execute agent with full monitoring and progress tracking."""
        agent_start_time = time.time()

        self._emit_event(
            "agent_started",
            {"agent_name": agent_name, "timestamp": agent_start_time},
        )

        if self._progress_controller:
            await self._progress_controller.update_agent_progress(agent_name, "started")

        agent_input = self._dependency_resolver.get_agent_input(phase_input, agent_name)
        timeout = await self._get_agent_timeout(agent_config)

        executed = await self._execute_or_replay(agent_config, agent_input, timeout)

        await self._emit_agent_completion_events(
            agent_name, agent_start_time, memo_hit=executed.memo_hit
        )

        response = executed.response
        if isinstance(agent_config, ScriptAgentConfig) and reports_failure(response):
            return agent_name, AgentResult(
                status="failed",
                error=_script_failure_error(response),
                payload=_script_failure_payload(response),
            )

        return agent_name, AgentResult(
            status="success",
            response=response,
            model_instance=executed.model_instance,
            model_substituted=executed.model_substituted,
            memo_hit=executed.memo_hit,
            replayed_usage=executed.replayed_usage,
        )

    async def _execute_or_replay(
        self, agent_config: AgentConfig, agent_input: str, timeout: int | None
    ) -> _Executed:
        """Run the agent, or return what the memo holds for a model node.

        A hit returns no model instance, so no tokens are counted again; the
        original call's prompt-side facts ride along as ``replayed_usage``. A
        run that loses a store race returns the winner's response but keeps
        its own model instance, so the tokens it spent are counted, and it is
        not a hit. (``model_substituted`` is the winner's, as the response is;
        the model instance and its usage are the loser's own.) Only a
        successful, storable response is stored: not an empty one, and not
        one cut off at the token limit. A failure or timeout raises before
        anything is written. Any trouble making the key means this node runs
        without the memo on this run.
        """
        memo = self._memo
        key = (
            await self._memo_key(memo, agent_config, agent_input)
            if memo is not None and isinstance(agent_config, LlmAgentConfig)
            else None
        )
        if memo is None or key is None:
            return _Executed(
                *await self._execution_coordinator.execute_agent_with_timeout(
                    agent_config, agent_input, timeout
                )
            )
        stored = memo.lookup(key)
        if stored is not None:
            return _Executed(
                stored.response,
                None,
                stored.model_substituted,
                memo_hit=True,
                replayed_usage=stored.usage or None,
            )
        ran = _Executed(
            *await self._execution_coordinator.execute_agent_with_timeout(
                agent_config, agent_input, timeout
            )
        )
        if not is_storable(ran.response) or hit_the_length_limit(ran.model_instance):
            return ran
        entry = MemoEntry(
            ran.response, ran.model_substituted, usage_facts(ran.model_instance)
        )
        winner = memo.store(key, entry)
        if (winner.response, winner.model_substituted) == (
            entry.response,
            entry.model_substituted,
        ):
            return ran
        return ran._replace(
            response=winner.response, model_substituted=winner.model_substituted
        )

    async def _memo_key(
        self, memo: MemoContext, agent_config: AgentConfig, agent_input: str
    ) -> str | None:
        """The memo key of this node, or ``None`` (logged) when it cannot be
        made: the memo is optional, so a node never fails because of it."""
        path = (*self._memo_path, agent_config.name)
        try:
            if self._memo_config is not None:
                config = self._memo_config(agent_config)
            else:
                config = await self._resolve_profile(agent_config)
            return memo.key(path, agent_input, config)
        except Exception as error:
            node = "/".join(str(p) for p in path)
            first = (node, type(error).__name__) not in _warned_memo_keys
            _warned_memo_keys.add((node, type(error).__name__))
            logger.log(
                logging.WARNING if first else logging.DEBUG,
                "memo key for node %s could not be made; it runs without the memo",
                node,
                exc_info=first,
            )
            return None

    async def _get_agent_timeout(self, agent_config: AgentConfig) -> int | None:
        """Seconds this agent may run under the outer ``asyncio.wait_for``,
        or ``None`` for no outer bound.

        Script agents get ``None`` (#158). That is retiring a DUPLICATE
        bound, not the bound: the authoritative one is the same number
        applied to ``subprocess.run`` by ``ScriptAgentRunner``, and it is
        the only one that can actually reap the child. The outer timer
        additionally cannot fire during the one window it uniquely covers
        (script resolution and cache lookup, which is exactly what blocks
        the loop), and once script agents genuinely run concurrently it
        would charge queue delay against an agent's budget — producing
        timeouts an agent never experienced. Measured: 20 agents over 16
        slots reported timeouts after 10ms of work.
        """
        if isinstance(agent_config, ScriptAgentConfig | ClientEffectAgentConfig):
            return None
        enhanced_config = await self._resolve_profile(agent_config)
        return resolve_agent_timeout(enhanced_config, self._performance_config)

    async def _emit_agent_completion_events(
        self, agent_name: str, start_time: float, memo_hit: bool = False
    ) -> None:
        """Emit agent completion events and update progress."""
        agent_end_time = time.time()
        # Both operands are time.time() floats; the conversion cannot raise.
        duration_ms = int((agent_end_time - start_time) * 1000)

        payload: dict[str, Any] = {
            "agent_name": agent_name,
            "timestamp": agent_end_time,
            "duration_ms": duration_ms,
        }
        if memo_hit:
            payload["memo_hit"] = True
        self._emit_event("agent_completed", payload)

        if self._progress_controller:
            await self._progress_controller.update_agent_progress(
                agent_name, "completed"
            )

    async def _handle_agent_execution_failure(
        self, agent_config: AgentConfig, error: Exception
    ) -> tuple[str, AgentResult]:
        """Handle agent execution failure and return error result."""
        agent_name = agent_config.name
        agent_end_time = time.time()

        message = _error_text(error)
        self._emit_event(
            "agent_completed",
            {
                "agent_name": agent_name,
                "timestamp": agent_end_time,
                "duration_ms": 0,
                "error": message,
            },
        )

        return agent_name, AgentResult(
            status="failed",
            error=message,
        )

    async def _handle_agent_suspension(
        self, agent_config: AgentConfig, pending: EffectPending
    ) -> tuple[str, AgentResult]:
        """Record a node waiting on the client's answer: neither done nor failed.

        A child run's own failure stays on the node as its response."""
        self._emit_event(
            "agent_completed",
            {
                "agent_name": agent_config.name,
                "timestamp": time.time(),
                "duration_ms": 0,
                "suspended": True,
            },
        )
        response = (
            json.dumps(pending.child_result)
            if pending.child_result is not None
            else None
        )
        return agent_config.name, AgentResult(status="suspended", response=response)
