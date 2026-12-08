"""Ensemble execution with agent coordination."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from llm_orc.core.auth.authentication import CredentialStorage
from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.ensemble_config import (
    EnsembleConfig,
    EnsembleLoader,
    child_ensemble_search_dirs,
)
from llm_orc.core.config.state import (
    ARTIFACTS_DIRNAME,
    CACHE_DIRNAME,
    resolve_state_dir,
)
from llm_orc.core.execution.artifact_manager import ArtifactManager
from llm_orc.core.execution.effects import EffectContext
from llm_orc.core.execution.fan_out.coordinator import FanOutCoordinator
from llm_orc.core.execution.fan_out.expander import FanOutExpander
from llm_orc.core.execution.fan_out.gatherer import FanOutGatherer
from llm_orc.core.execution.loop_records import LoopRecorder
from llm_orc.core.execution.memo import MemoContext
from llm_orc.core.execution.monitoring.agent_resource_monitor import (
    AgentResourceMonitor,
)
from llm_orc.core.execution.monitoring.phase_monitor import PhaseMonitor
from llm_orc.core.execution.monitoring.streaming_progress_tracker import (
    StreamingProgressTracker,
)
from llm_orc.core.execution.node_events import NodeEventSink, NodePath
from llm_orc.core.execution.outcome import (
    Outcome,
    child_has_errors,
    outcome_of,
    stamp_outcome,
)
from llm_orc.core.execution.phases.agent_dispatcher import AgentDispatcher
from llm_orc.core.execution.phases.agent_execution_coordinator import (
    AgentExecutionCoordinator,
)
from llm_orc.core.execution.phases.agent_request_processor import (
    AgentRequestProcessor,
)
from llm_orc.core.execution.phases.dependency_analyzer import DependencyAnalyzer
from llm_orc.core.execution.phases.dependency_resolver import DependencyResolver
from llm_orc.core.execution.phases.dispatch_resolver import DispatchResolver
from llm_orc.core.execution.phases.guard_evaluator import GuardEvaluator
from llm_orc.core.execution.phases.phase_result_processor import PhaseResultProcessor
from llm_orc.core.execution.progress_controller import NoOpProgressController
from llm_orc.core.execution.result_types import AgentResult, ExecutionResult
from llm_orc.core.execution.results_processor import (
    create_initial_result,
    finalize_result,
    resolve_deliverable,
)
from llm_orc.core.execution.runners.client_effect_runner import ClientEffectRunner
from llm_orc.core.execution.runners.dynamic_dispatch_runner import (
    DynamicDispatchRunner,
)
from llm_orc.core.execution.runners.ensemble_runner import EnsembleAgentRunner
from llm_orc.core.execution.runners.llm_runner import LlmAgentRunner
from llm_orc.core.execution.runners.loop_runner import LoopAgentRunner
from llm_orc.core.execution.scripting.agent_runner import ScriptAgentRunner
from llm_orc.core.execution.scripting.cache import ScriptCache, ScriptCacheConfig
from llm_orc.core.execution.scripting.user_input_handler import (
    ScriptUserInputHandler,
)
from llm_orc.core.execution.usage_collector import UsageCollector
from llm_orc.core.execution.utils import terminal_agent_names
from llm_orc.core.models.model_factory import (
    ModelFactory,
    validate_think_options_for_ensemble,
)
from llm_orc.core.validation import (
    EnsembleExecutionResult,
    ValidationConfig,
    ValidationEvaluator,
)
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


def classify_failure_type(error_message: str) -> str:
    """Classify failure type based on error message for enhanced events.

    Args:
        error_message: The error message to classify

    Returns:
        Failure type: 'oauth_error', 'authentication_error', 'model_loading',
        or 'runtime_error'
    """
    error_lower = error_message.lower()

    # OAuth-specific errors
    if any(
        oauth_term in error_lower
        for oauth_term in [
            "oauth",
            "token refresh",
            "invalid_grant",
            "refresh token",
        ]
    ):
        return "oauth_error"

    # Authentication errors (API keys, etc.)
    if any(
        auth_term in error_lower
        for auth_term in [
            "authentication",
            "invalid x-api-key",
            "unauthorized",
            "401",
        ]
    ):
        return "authentication_error"

    # Model loading errors
    if any(
        loading_term in error_lower
        for loading_term in [
            "model loading",
            "failed to load model",
            "network error",
            "connection failed",
            "timeout",
            "not found",
            "not available",
            "model provider",
        ]
    ):
        return "model_loading"

    # Default to runtime error
    return "runtime_error"


async def _run_validation(
    config: EnsembleConfig, result: ExecutionResult, start_time: float
) -> Any:
    """Run validation on execution results.

    Args:
        config: Ensemble configuration
        result: Execution results
        start_time: Execution start time

    Returns:
        ValidationResult object
    """
    from datetime import datetime

    # Parse validation config (mypy needs explicit type annotation)
    validation_dict: dict[str, Any] = config.validation or {}
    validation_config = ValidationConfig(**validation_dict)

    # Convert execution results to EnsembleExecutionResult format
    execution_order = [
        agent.name for agent in config.agents if agent.name in result.results
    ]

    # Convert agent outputs, handling both dict and string responses
    agent_outputs = {}
    for agent_name, agent_result in result.results.items():
        response = agent_result.get("response", {})
        if response is None:
            # a failed, skipped or suspended node has no output to validate
            continue
        # If response is a string, try to parse as JSON first
        if isinstance(response, str):
            try:
                import json as json_module

                agent_outputs[agent_name] = json_module.loads(response)
            except (json_module.JSONDecodeError, ValueError):
                # Not JSON, wrap in dict
                agent_outputs[agent_name] = {"output": response}
        else:
            agent_outputs[agent_name] = response

    execution_time = time.time() - start_time

    ensemble_result = EnsembleExecutionResult(
        ensemble_name=config.name,
        execution_order=execution_order,
        agent_outputs=agent_outputs,
        execution_time=execution_time,
        timestamp=datetime.now(),
    )

    # Run validation
    evaluator = ValidationEvaluator()
    return await evaluator.evaluate(config.name, ensemble_result, validation_config)


class EnsembleExecutor:
    """Executes ensembles of agents and coordinates their responses."""

    def __init__(
        self,
        project_dir: Path | None = None,
        *,
        _config_manager: ConfigurationManager,
        _credential_storage: CredentialStorage,
        _model_factory: ModelFactory,
        _depth: int = 0,
        _save_artifacts: bool = True,
    ) -> None:
        """Initialize the ensemble executor.

        For child executors, immutable infrastructure is shared from the
        parent while mutable state is freshly created (Invariant 10).

        Use ExecutorFactory.create_root_executor() to construct a top-level
        executor, or ExecutorFactory.create_child_executor() for nested ones.
        """
        self._project_dir = project_dir
        self._depth = _depth
        self._save_artifacts = _save_artifacts

        # Immutable infrastructure: must be supplied by caller (factory)
        if _config_manager is None:
            msg = (
                "config_manager is required. "
                "Use ExecutorFactory.create_root_executor() instead."
            )
            raise ValueError(msg)
        self._config_manager = _config_manager

        if _credential_storage is None:
            msg = (
                "credential_storage is required. "
                "Use ExecutorFactory.create_root_executor() instead."
            )
            raise ValueError(msg)
        self._credential_storage = _credential_storage

        # Load performance configuration
        self._performance_config = self._config_manager.load_performance_config()

        # Phase 5: Unified event system - shared event queue for streaming
        self._streaming_event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        # Immutable infrastructure: must be supplied by caller (factory)
        if _model_factory is None:
            msg = (
                "model_factory is required. "
                "Use ExecutorFactory.create_root_executor() instead."
            )
            raise ValueError(msg)
        self._model_factory = _model_factory
        self._dependency_analyzer = DependencyAnalyzer()
        self._dependency_resolver = DependencyResolver(
            self._get_agent_role_description,
            self._get_agent_config,
            self._terminal_agents_for_ensemble,
        )
        self._guard_evaluator = GuardEvaluator()
        self._usage_collector = UsageCollector()

        self._streaming_progress_tracker = StreamingProgressTracker()
        self._artifact_manager = ArtifactManager(
            artifacts_dir=resolve_state_dir(self._config_manager.local_config_dir)
            / ARTIFACTS_DIRNAME
        )
        self._progress_controller = NoOpProgressController()
        self._agent_request_processor = AgentRequestProcessor(self._dependency_resolver)

        # Fan-out support (issue #73)
        self._fan_out_expander = FanOutExpander()
        self._fan_out_gatherer = FanOutGatherer(self._fan_out_expander)
        self._fan_out_coordinator = FanOutCoordinator(
            self._fan_out_expander, self._fan_out_gatherer
        )

        self._agent_executor = AgentResourceMonitor(self._performance_config)

        # Initialize script cache for reproducible research
        self._script_cache_config = self._load_script_cache_config()
        self._script_cache = ScriptCache(self._script_cache_config)

        self._script_agent_runner = ScriptAgentRunner(
            self._script_cache,
            self._usage_collector,
            self._progress_controller,
            self._emit_performance_event,
            self._project_dir,
            performance_config=self._performance_config,
            run_dir=self._config_manager.run_layer_dir,
        )

        self._llm_agent_runner = LlmAgentRunner(
            self._model_factory,
            self._config_manager,
            self._usage_collector,
            self._emit_performance_event,
            classify_failure_type,
            performance_config=self._performance_config,
        )

        depth_limit = int(
            self._performance_config.get("execution", {}).get("max_ensemble_depth", 5)
        )
        self._ensemble_loader = EnsembleLoader()
        self._ensemble_agent_runner = EnsembleAgentRunner(
            ensemble_loader=self._resolve_ensemble_reference,
            parent_executor=self,
            current_depth=self._depth,
            depth_limit=depth_limit,
        )
        self._loop_agent_runner = LoopAgentRunner(
            ensemble_loader=self._resolve_ensemble_reference,
            parent_executor=self,
            current_depth=self._depth,
            depth_limit=depth_limit,
        )
        self._dynamic_dispatch_runner = DynamicDispatchRunner(
            ensemble_loader=self._resolve_ensemble_reference,
            parent_executor=self,
            current_depth=self._depth,
            depth_limit=depth_limit,
        )
        self._dispatch_resolver = DispatchResolver()
        # A serve's request: answered client calls in, pending calls out. Child
        # runs share the root's context; the path is where this run sits.
        self._effect_context: EffectContext | None = None
        self._effect_path: NodePath = ()
        self._client_effect_runner = ClientEffectRunner()
        # The model node memo: shared with child runs, like the effect context.
        self._memo_context: MemoContext | None = None
        self._memo_path: NodePath = ()

        # Initialize execution coordinator with agent executor function
        # Use a wrapper that goes through _execute_agent for test patchability
        async def agent_executor_wrapper(
            agent_config: AgentConfig, input_data: str
        ) -> tuple[str, ModelInterface | None, bool]:
            return await self._execute_agent(agent_config, input_data)

        self._execution_coordinator = AgentExecutionCoordinator(
            self._performance_config, agent_executor_wrapper
        )

        self._node_sink: NodeEventSink | None = None
        self._node_path: NodePath = ()
        # #183: a root run that saves its record keeps each loop iteration's
        # node results for it (a fresh recorder per run, see _execute_core);
        # child runs share the root's list.
        self._loop_recorder: LoopRecorder | None = None
        self._loop_agent_runner.attach_recorder(None)
        self._agent_dispatcher = AgentDispatcher(
            self._execution_coordinator,
            self._dependency_resolver,
            self._progress_controller,
            self._emit_performance_event,
            lambda cfg: self._llm_agent_runner._resolve_model_profile_to_config(cfg),
            self._performance_config,
            memo_config_fn=lambda cfg: self._llm_agent_runner.memo_config(cfg),
        )

        self._phase_monitor = PhaseMonitor(
            self._agent_executor, self._emit_performance_event
        )
        self._phase_result_processor = PhaseResultProcessor(
            self._agent_request_processor,
            self._usage_collector,
            self._emit_performance_event,
        )
        self._ensemble_metadata: dict[str, Any] = {}
        self._agent_configs: list[AgentConfig] | None = None

    def attach_node_sink(self, sink: NodeEventSink | None, path: NodePath = ()) -> None:
        """Report each node's start and end to ``sink`` (#183); child runs
        inherit it, with ``path`` extended by the node that started them."""
        self._node_sink = sink
        self._node_path = path
        self._agent_dispatcher.attach_node_sink(sink, path)

    def attach_effect_context(
        self, context: EffectContext | None, path: NodePath = ()
    ) -> None:
        """Answer ``client:`` nodes from ``context``; child runs share it, with
        ``path`` extended by the node that started them."""
        self._effect_context = context
        self._effect_path = path
        self._client_effect_runner.attach_context(context, path)

    def attach_memo_context(
        self, context: MemoContext | None, path: NodePath = ()
    ) -> None:
        """Keep each model node's result in ``context``; child runs share it,
        with ``path`` extended by the node (and loop iteration) that started
        them, so one node name in two places never shares an entry."""
        self._memo_context = context
        self._memo_path = path
        self._agent_dispatcher.attach_memo(context, path)

    def attach_loop_recorder(self, recorder: LoopRecorder | None) -> None:
        """Share the root run's loop recorder with this child run (#183)."""
        self._loop_recorder = recorder
        self._loop_agent_runner.attach_recorder(recorder)

    def set_max_concurrent_agents(self, n: int) -> None:
        """Override the max concurrent agents for this executor.

        Args:
            n: Maximum number of agents to run in parallel per phase.
               0 means unlimited.
        """
        self._agent_dispatcher._semaphore = asyncio.Semaphore(n) if n > 0 else None

    def _load_script_cache_config(self) -> ScriptCacheConfig:
        """Load script cache configuration from performance config.

        Every default is read off ``ScriptCacheConfig`` rather than
        restated here. They WERE restated, and the copy drifted: this
        function hardcoded ``enabled=True`` while the dataclass shipped
        ``False``, so the disabled default was inert for every project
        without an explicit opt-out — which is every fresh install, since
        ``templates/global-config.yaml`` writes no ``script_cache`` block
        and ``load_performance_config`` has no such key in its defaults.
        The dataclass is the one place the defaults live.

        The block is normalised because a hand-edited YAML value is not
        always a mapping, and every non-mapping shape used to raise
        ``AttributeError`` out of executor construction — killing every
        invocation, not just caching:

        - ``script_cache:`` with no body parses to ``None``. This is what
          commenting out the one key under it leaves behind.
        - ``script_cache: true`` / ``false`` is at least as plausible a
          hand-edit, and is read as the ``enabled`` flag it obviously
          means. An earlier fix used a bare ``or {}``, which closed the
          falsy half only: ``true`` still crashed, and ``false`` silently
          fell back to defaults. That second one was harmless solely
          because the default is currently off — the moment #161
          justifies flipping it back, ``script_cache: false`` would have
          silently ENABLED the cache.
        - anything else (a string, a list) cannot be interpreted, so it
          falls back to defaults rather than crashing. Computing a cache
          config must not be the thing that takes down the executor.
        """
        raw = self._performance_config.get("script_cache")
        cache_config: dict[str, Any]
        if isinstance(raw, dict):
            cache_config = raw
        elif isinstance(raw, bool):
            cache_config = {"enabled": raw}
        else:
            cache_config = {}
        defaults = ScriptCacheConfig()

        # A run with a layer never caches: an entry's identity would name
        # a path that is deleted when the run ends (Arc 4).
        enabled = cache_config.get("enabled", defaults.enabled)
        if self._config_manager.run_layer_dir is not None:
            enabled = False

        return ScriptCacheConfig(
            enabled=enabled,
            ttl_seconds=cache_config.get("ttl_seconds", defaults.ttl_seconds),
            max_size=cache_config.get("max_size", defaults.max_size),
            persist_to_artifacts=cache_config.get(
                "persist_to_artifacts", defaults.persist_to_artifacts
            ),
            artifact_base_dir=self._artifact_manager.base_dir,
            cache_dir=resolve_state_dir(self._config_manager.local_config_dir)
            / CACHE_DIRNAME,
        )

    # Phase 5: Performance hooks system removed - events go directly to streaming queue

    def _emit_performance_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Emit performance monitoring events to unified streaming queue.

        Phase 5: Events go directly to streaming queue instead of hooks.
        This eliminates the dual event system architecture.
        """
        event = {
            "type": event_type,
            "data": data,
        }

        # Put event in queue (non-blocking)
        try:
            self._streaming_event_queue.put_nowait(event)
        except asyncio.QueueFull:
            # Silently ignore if queue is full to avoid breaking execution
            pass

    async def execute_streaming(
        self, config: EnsembleConfig, input_data: str
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Execute ensemble with streaming progress updates.

        Yields progress events during execution for real-time monitoring.
        Events include: execution_started, agent_progress, execution_completed,
        agent_fallback_started, agent_fallback_completed, agent_fallback_failed.

        Phase 5: Unified event system - merges progress and performance events.
        """
        # Clear the event queue before starting
        while not self._streaming_event_queue.empty():
            try:
                self._streaming_event_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        # Use StreamingProgressTracker for execution tracking
        start_time = time.time()
        execution_task = asyncio.create_task(self.execute(config, input_data))

        # Merge events from progress tracker and performance queue. A caller
        # that stops reading leaves the task running, and its script
        # subprocesses go on writing into the run layer: cancel it and wait.
        try:
            async for event in self._merge_streaming_events(
                self._streaming_progress_tracker.track_execution_progress(
                    config, execution_task, start_time
                )
            ):
                yield event
        finally:
            if not execution_task.done():
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)

    async def _merge_streaming_events(
        self, progress_events: AsyncGenerator[dict[str, Any], None]
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Merge progress events with performance events from the unified queue.

        Phase 5: This eliminates the dual event system by combining both streams.
        """
        try:
            async for progress_event in progress_events:
                yield progress_event

                # Yield any accumulated performance events
                async for perf_event in self._yield_queued_performance_events():
                    yield perf_event

                # Small delay to allow any concurrent performance events to be queued
                await asyncio.sleep(0.001)

                # Yield performance events again after delay
                async for perf_event in self._yield_queued_performance_events():
                    yield perf_event

                # If execution is completed, mark progress as done
                if progress_event.get("type") == "execution_completed":
                    break
        except Exception:
            logger.warning("Streaming event merger failed", exc_info=True)

        # After progress is done, yield any remaining performance events
        async for perf_event in self._yield_queued_performance_events():
            yield perf_event

    async def _yield_queued_performance_events(
        self,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield all currently queued performance events."""
        while not self._streaming_event_queue.empty():
            try:
                performance_event = self._streaming_event_queue.get_nowait()
                yield performance_event
            except asyncio.QueueEmpty:
                break

    async def execute(self, config: EnsembleConfig, input_data: str) -> dict[str, Any]:
        """Execute an ensemble and return structured results.

        Automatically detects if the ensemble requires user input and switches to
        interactive mode if needed.
        """
        # Check if this ensemble requires interactive mode
        if self._detect_interactive_ensemble(config):
            user_input_handler = self._create_user_input_handler()
            return await self.execute_with_user_input(
                config, input_data, user_input_handler
            )

        # Start ensemble execution with progress controller
        if self._progress_controller:
            await self._progress_controller.start_ensemble(config.name)

        final_result, _ = await self._execute_core(config, input_data)

        # Add execution order for validation
        final_result.execution_order = [
            agent.name for agent in config.agents if agent.name in final_result.results
        ]

        # Complete ensemble execution with progress controller
        if self._progress_controller:
            await self._progress_controller.complete_ensemble()

        result_dict = final_result.to_dict()

        return result_dict

    def _detect_interactive_ensemble(self, config: EnsembleConfig) -> bool:
        """Detect if ensemble contains scripts that require user input.

        Uses ScriptUserInputHandler to analyze the ensemble configuration
        and determine if any agents require interactive execution.

        Args:
            config: Ensemble configuration to analyze

        Returns:
            True if ensemble requires user input, False otherwise
        """
        handler = ScriptUserInputHandler()
        return handler.ensemble_requires_user_input(config)

    def _create_user_input_handler(self) -> ScriptUserInputHandler:
        """Create a user input handler for interactive execution.

        Returns:
            Configured ScriptUserInputHandler instance
        """
        return ScriptUserInputHandler()

    async def _initialize_execution_setup(
        self, config: EnsembleConfig, input_data: str
    ) -> tuple[ExecutionResult, dict[str, Any]]:
        """Initialize execution setup.

        Args:
            config: Ensemble configuration
            input_data: Initial input data

        Returns:
            Tuple of (result, results_dict)
        """
        # Store agent configs for role descriptions
        self._agent_configs = config.agents

        # Initialize result structure
        result = create_initial_result(config.name, input_data, len(config.agents))
        results_dict: dict[str, Any] = result.results

        # Reset usage collector for this execution
        self._usage_collector.reset()

        return result, results_dict

    async def _analyze_and_prepare_phases(
        self, config: EnsembleConfig
    ) -> list[list[AgentConfig]]:
        """Analyze dependencies and prepare execution phases.

        Args:
            config: Ensemble configuration

        Returns:
            List of phases, each containing list of agent configs
        """
        dependency_analysis = (
            self._dependency_analyzer.analyze_enhanced_dependency_graph(config.agents)
        )
        phases: list[list[AgentConfig]] = dependency_analysis["phases"]
        return phases

    def _partition_by_guard(
        self,
        phase_agents: list[AgentConfig],
        results_dict: dict[str, Any],
        base_input: str | None = None,
    ) -> tuple[list[AgentConfig], list[tuple[str, str]]]:
        """Drop nodes whose guard fails, recording each as skipped.

        Guards are evaluated against accumulated upstream results, which are
        complete for this phase's dependencies by topological ordering. A
        skipped node is recorded so downstream guards and joins can see it.
        A skip caused by dependency cascading (fail-closed-composition rule
        1 — no dependency succeeded) carries a ``reason`` naming each
        upstream agent and its status; a plain ``when:``-false skip does
        not (there is nothing to name). A node with a suspended dependency
        is recorded ``suspended`` before any of that is decided.

        Returns ``(active, handled_failures)``: the second element pairs
        the name of every active agent that is about to run ONLY because
        ``on_dependency_failure: run`` overrode rule 1 (X1) with the same
        upstream-naming text ``dependency_skip_reason`` would have given
        it had it been skipped instead. The caller marks
        ``handled_failure: True`` and ``handled_failure_reason`` on its
        result once the agent has one, so it does not count as a
        succeeded terminal even though it ran and produced the refusal/
        deliverable, and a parent that fails over it names the real
        upstream failure, not just the handler's own (unremarkable)
        status.
        """
        active: list[AgentConfig] = []
        handled_failures: list[tuple[str, str]] = []
        for agent_config in phase_agents:
            if self._guard_evaluator.is_suspended(agent_config, results_dict):
                results_dict[agent_config.name] = stamp_outcome(
                    {
                        "response": None,
                        "status": "suspended",
                        "model_substituted": False,
                    }
                )
                continue
            if self._guard_evaluator.should_run(agent_config, results_dict, base_input):
                active.append(agent_config)
                if self._guard_evaluator.handled_failure(agent_config, results_dict):
                    failure_text = self._guard_evaluator.dependency_failure_text(
                        agent_config, results_dict
                    )
                    handled_failures.append((agent_config.name, failure_text))
                continue
            skip_record: dict[str, Any] = {
                "response": None,
                "status": "skipped",
                "model_substituted": False,
            }
            reason = self._guard_evaluator.dependency_skip_reason(
                agent_config, results_dict
            )
            if reason is not None:
                skip_record["reason"] = reason
            stamp_outcome(skip_record)
            results_dict[agent_config.name] = skip_record
        return active, handled_failures

    def _partition_by_input_key_contract(
        self,
        phase_agents: list[AgentConfig],
        results_dict: dict[str, Any],
    ) -> tuple[list[AgentConfig], bool]:
        """Drop non-fan-out child-execution nodes whose ``input_key``
        contract can't be honored, recording each as failed.

        Runs after ``_partition_by_guard`` so it only sees agents rule 1
        already let through (a node with no successful dependency at all
        is already skipped by then). This catches the narrower case: the
        node's ``input_key`` source (``depends_on[0]``) specifically did
        not succeed, even though some other dependency did (fail-closed-
        composition, the input_key/depends_on[0] decision).

        Returns ``(active, any_failed)``. A failure here never reaches
        the agent dispatcher, so it never appears in a dispatched phase's
        own results — the caller must fold ``any_failed`` into
        ``phase_has_errors`` itself, the same way fan-out contract
        failures are folded in.
        """
        active: list[AgentConfig] = []
        any_failed = False
        for agent_config in phase_agents:
            error = self._dependency_resolver.child_input_key_contract_error(
                agent_config, results_dict
            )
            if error is None:
                active.append(agent_config)
                continue
            any_failed = True
            results_dict[agent_config.name] = stamp_outcome(
                {
                    "response": None,
                    "status": "failed",
                    "model_substituted": False,
                    "error": error,
                }
            )
        return active, any_failed

    def _propagate_child_execution_errors(
        self, agents: list[AgentConfig], results_dict: dict[str, Any]
    ) -> bool:
        """Fold a child execution's OWN subtree errors into its node's
        ``has_errors`` (addendum 2026-09-23): a ``succeeded``
        ``ensemble:``/``dispatch:``/``loop:`` node (a terminal succeeded,
        so ``terminal_failure_summary`` did not raise) can still wrap a
        subtree where some OTHER, non-terminal agent failed — that fact
        must not vanish just because the node's own outcome reads ok.
        Mutates each such node's stored record in place and returns
        whether any of them actually had a subtree error, for the
        caller to fold into the ensemble-level ``has_errors``.

        Checked for every ``ChildExecutionConfig`` agent declared in the
        ensemble, fan-out original or not: a plain node's response is
        the child's own result (str or dict); a gathered fan-out
        original's response is a list, one child result per instance.
        Fan-out INSTANCES themselves are not in ``agents`` (only their
        original declaration is) so are not visited a second time.
        """
        any_new_error = False
        for agent_config in agents:
            if not isinstance(
                agent_config,
                EnsembleAgentConfig | LoopAgentConfig | DynamicDispatchAgentConfig,
            ):
                continue
            record = results_dict.get(agent_config.name)
            if not isinstance(record, dict):
                continue
            response = record.get("response")
            if record.get("fan_out") and isinstance(response, list):
                subtree_errors = any(child_has_errors(item) for item in response)
            else:
                subtree_errors = child_has_errors(response)
            if subtree_errors and not record.get("has_errors"):
                record["has_errors"] = True
                any_new_error = True
        return any_new_error

    async def _execute_phase_with_monitoring(
        self,
        phase_index: int,
        phase_agents: list[AgentConfig],
        input_data: str | dict[str, str],
        results_dict: dict[str, Any],
        total_phases: int = 1,
        base_input: str | None = None,
    ) -> tuple[bool, int]:
        """Execute a phase with full monitoring, fan-out, and user input counting.

        ``base_input`` is the raw ensemble input. Past phase 0, ``input_data``
        is the per-agent dict from ``enhance_input_with_dependencies``, keyed
        by pre-expansion names, so a fan-out original's entry is the ENHANCED
        input (the LLM dependency envelope). The original never executes once
        it fans out; its instances read that entry as their base input, and
        the fan-out frame promises the original ensemble input (#202). So the
        entry is replaced with ``base_input`` for every original that fans
        out, and left alone for one that does not (zero instances: the
        original runs as a single agent with its enhanced input).

        Returns:
            Tuple of (has_errors, user_inputs_collected)
        """
        phase_agents, handled_failures = self._partition_by_guard(
            phase_agents, results_dict, base_input
        )
        phase_agents, input_key_contract_failed = self._partition_by_input_key_contract(
            phase_agents, results_dict
        )
        phase_agents = self._dispatch_resolver.resolve_targets(
            phase_agents, results_dict
        )

        ready_fan_out_agents, failed_fan_out_agents = (
            self._fan_out_coordinator.detect_in_phase(phase_agents, results_dict)
        )
        expanded_agents = list(phase_agents)
        fan_out_original_names: list[str] = []

        for agent_config, upstream_array in ready_fan_out_agents:
            expanded_agents = [
                a for a in expanded_agents if a.name != agent_config.name
            ]
            instances = self._fan_out_coordinator.expand_agent(
                agent_config, upstream_array
            )
            expanded_agents.extend(instances)
            fan_out_original_names.append(agent_config.name)

        # A fan-out contract failure fails the agent closed: it never
        # runs un-expanded on a response it can't honor.
        for agent_config, error_message in failed_fan_out_agents:
            expanded_agents = [
                a for a in expanded_agents if a.name != agent_config.name
            ]
            results_dict[agent_config.name] = stamp_outcome(
                {
                    "response": None,
                    "status": "failed",
                    "model_substituted": False,
                    "error": error_message,
                }
            )

        if fan_out_original_names and base_input is not None:
            if isinstance(input_data, dict):
                input_data = {
                    **input_data,
                    **dict.fromkeys(fan_out_original_names, base_input),
                }

        self._emit_performance_event(
            "phase_started",
            {
                "phase_index": phase_index,
                "phase_agents": [agent.name for agent in expanded_agents],
                "total_phases": total_phases,
            },
        )

        # Start per-phase monitoring for performance feedback
        phase_start_time = time.time()
        await self._phase_monitor.start(phase_index, expanded_agents)

        try:
            # Execute agents in this phase in parallel
            phase_results = await self._agent_dispatcher.execute_agents_in_phase(
                expanded_agents, input_data
            )

            # Count user inputs from phase results
            user_inputs_from_phase = self._count_user_inputs_from_phase_results(
                phase_results
            )

            # Process parallel execution results
            phase_has_errors = await self._phase_result_processor.process_phase_results(
                phase_results, results_dict, expanded_agents
            )
            phase_has_errors = (
                phase_has_errors
                or bool(failed_fan_out_agents)
                or input_key_contract_failed
            )

            # Gather fan-out instance results under original agent names
            for original_name in fan_out_original_names:
                gathered = self._fan_out_coordinator.gather_results(
                    original_name, results_dict
                )
                results_dict[original_name] = gathered

            # X1: a node that ran only because on_dependency_failure: run
            # overrode rule 1 (no dependency succeeded) is marked on its
            # own result — its status stays as reported for its own
            # execution, but it does not count as a succeeded terminal
            # for parent-status/cascade purposes (outcome.is_ok), and
            # the reason it ran names the real upstream failure it
            # handled. Only when the node's OWN execution succeeded
            # (addendum 2026-09-23, the table's "and its own execution
            # succeeded" clause): a handled-failure node that itself
            # crashed, or one a later partition step (the input_key
            # contract check) rejected before it ever ran, is a plain
            # failure — stamping handled_failure over that record would
            # misreport a node that never ran as "ran to cover a
            # failure". Re-stamped through stamp_outcome so outcome
            # becomes handled_failure and has_errors follows, rather
            # than setting the raw handled_failure key directly.
            for name, reason in handled_failures:
                record = results_dict.get(name)
                if isinstance(record, dict) and outcome_of(record) is Outcome.SUCCEEDED:
                    record["handled_failure"] = True
                    record["handled_failure_reason"] = reason
                    stamp_outcome(record)

        finally:
            # Stop per-phase monitoring and collect metrics
            phase_duration = time.time() - phase_start_time
            await self._phase_monitor.stop(phase_index, expanded_agents, phase_duration)

        # Emit phase completion event
        self._phase_result_processor.emit_phase_completed_event(
            phase_index, phase_agents, results_dict
        )

        return phase_has_errors, user_inputs_from_phase

    async def execute_with_user_input(
        self,
        config: EnsembleConfig,
        input_data: str,
        user_input_handler: ScriptUserInputHandler,
    ) -> dict[str, Any]:
        """Execute an ensemble with user input handling support."""
        final_result, user_inputs_collected = await self._execute_core(
            config, input_data, track_user_inputs=True
        )

        # Add interactive-specific metadata
        self._add_interactive_metadata(final_result, user_inputs_collected)

        return final_result.to_dict()

    async def _execute_core(
        self,
        config: EnsembleConfig,
        input_data: str,
        *,
        track_user_inputs: bool = False,
    ) -> tuple[ExecutionResult, int]:
        """Core execution logic shared by execute() and execute_with_user_input().

        Returns:
            Tuple of (final_result, user_inputs_collected)
        """
        # Invariant 14: structural errors caught before any agent runs —
        # a think/provider mismatch must fail the whole ensemble, never
        # reach the runtime fallback chain and come out as a quiet
        # substitution (fail-closed-composition plan §C).
        validate_think_options_for_ensemble(config.agents, self._config_manager)

        if self._save_artifacts:
            # The record belongs to this run: a prior run that raised, was
            # cancelled or never reached finalize leaves nothing in it.
            # Overlapping runs on one instance share this state, as they share
            # the node sink; production builds a new root per run.
            self.attach_loop_recorder(LoopRecorder())

        start_time = time.time()

        # Apply strict_schema_validation from ensemble config to script runner
        validation_dict: dict[str, Any] = config.validation or {}
        strict_schema = validation_dict.get("strict_schema_validation", False)
        self._script_agent_runner._strict_schema = bool(strict_schema)

        result, results_dict = await self._initialize_execution_setup(
            config, input_data
        )

        phases = await self._analyze_and_prepare_phases(config)

        has_errors = False
        user_inputs_collected = 0

        for phase_index, phase_agents in enumerate(phases):
            if phase_index == 0:
                phase_input: str | dict[str, str] = input_data
            else:
                phase_input = self._dependency_resolver.enhance_input_with_dependencies(
                    input_data, phase_agents, results_dict
                )

            (
                phase_has_errors,
                user_inputs_from_phase,
            ) = await self._execute_phase_with_monitoring(
                phase_index,
                phase_agents,
                phase_input,
                results_dict,
                len(phases),
                base_input=input_data,
            )
            has_errors = has_errors or phase_has_errors
            if track_user_inputs:
                user_inputs_collected += user_inputs_from_phase

        has_errors = (
            self._propagate_child_execution_errors(config.agents, results_dict)
            or has_errors
        )

        final_result = await self._finalize_execution_results(
            config, result, has_errors, start_time
        )

        # Add processed agent requests to metadata if any exist
        ensemble_metadata = self._phase_result_processor.get_ensemble_metadata()
        if ensemble_metadata.get("processed_agent_requests"):
            processed = ensemble_metadata["processed_agent_requests"]
            final_result.metadata.processed_agent_requests = processed

        return final_result, user_inputs_collected

    def _count_user_inputs_from_phase_results(
        self, phase_results: dict[str, Any]
    ) -> int:
        """Count user inputs collected from phase results.

        Args:
            phase_results: Results from executing agents in a phase

        Returns:
            Number of user inputs collected
        """
        user_inputs_collected = 0
        for _agent_name, agent_result in phase_results.items():
            if isinstance(agent_result, AgentResult):
                response = agent_result.response
            else:
                response = agent_result.get("response")
            if response and isinstance(response, dict):
                # Check if this was an interactive script result
                if response.get("collected_data"):
                    user_inputs_collected += 1
        return user_inputs_collected

    def _add_interactive_metadata(
        self, final_result: ExecutionResult, user_inputs_collected: int
    ) -> None:
        """Add interactive mode metadata to final result.

        Args:
            final_result: The ExecutionResult to modify
            user_inputs_collected: Number of user inputs collected
        """
        final_result.metadata.interactive_mode = True
        final_result.metadata.user_inputs_collected = user_inputs_collected

    async def _finalize_execution_results(
        self,
        config: EnsembleConfig,
        result: ExecutionResult,
        has_errors: bool,
        start_time: float,
    ) -> ExecutionResult:
        """Finalize execution results with usage, stats, and artifact saving.

        Args:
            config: Ensemble configuration
            result: Initial result structure
            has_errors: Whether any errors occurred during execution
            start_time: Execution start time

        Returns:
            Finalized ExecutionResult
        """
        # Get collected usage and adaptive stats, then finalize result using processor
        agent_usage = self._usage_collector.get_agent_usage()
        adaptive_stats = self._agent_executor.get_adaptive_stats()
        suspended = any(
            outcome_of(r) is Outcome.SUSPENDED for r in result.results.values()
        )
        final_result = finalize_result(
            result, agent_usage, has_errors, start_time, adaptive_stats, suspended
        )

        # ADR-035 D1: resolve the single-deliverable contract here, where
        # the config's depends_on graph is known — downstream consumers
        # (substrate write, handler projections) read the field instead of
        # reconstructing the terminal node from the results dict.
        # A suspended run has none: the answer is still to come, and an
        # unrelated terminal's output must not stand in for it.
        if suspended:
            final_result.pending = self._pending_calls(recorded=self._depth > 0)
        else:
            final_result.deliverable = resolve_deliverable(
                final_result.results, config.agents
            )

        # Run validation if config is present; a suspended run has no outputs
        # to validate yet
        if config.validation is not None and not suspended:
            validation_result = await _run_validation(config, final_result, start_time)
            final_result.validation_result = validation_result

        # Save artifacts (don't fail execution if saving fails)
        # Child executors skip artifact saving per Invariant 9
        if self._save_artifacts:
            record = final_result.to_dict()
            if self._loop_recorder is not None and self._loop_recorder.entries:
                # the record only: the returned result never carries it
                record["loop_iterations"] = self._loop_recorder.entries
            if suspended:
                # the record only: a write's content goes to the client alone
                record["pending"] = self._pending_calls(recorded=True)
            try:
                self._artifact_manager.save_execution_results(
                    config.name,
                    record,
                    relative_path=config.relative_path,
                )
            except Exception:
                logger.warning(
                    "Failed to save artifacts for ensemble %r",
                    config.name,
                    exc_info=True,
                )

        return final_result

    def _pending_calls(self, recorded: bool = False) -> list[dict[str, Any]]:
        """The calls the run waits on: as the result lists them for the caller,
        or, with ``recorded``, as the saved record may hold them."""
        if self._effect_context is None:
            return []
        return [
            c.recorded() if recorded else c.listed()
            for c in self._effect_context.pending
        ]

    def create_child_executor(
        self, depth: int, path: NodePath = ()
    ) -> "EnsembleExecutor":
        """Create a child executor for recursive ensemble execution.

        Shares immutable infrastructure (config manager, credential
        storage, model factory) but isolates mutable state (usage
        collector, event queue, streaming tracker) per Invariant 10.
        Disables artifact saving per Invariant 9.
        """
        from llm_orc.core.execution.executor_factory import ExecutorFactory

        child = ExecutorFactory.create_child_executor(self, depth)
        if self._node_sink is not None:
            # #183: the child reports to the same sink, under the node
            # (and loop iteration) that started it.
            child.attach_node_sink(self._node_sink, (*self._node_path, *path))
        if self._loop_recorder is not None:
            child.attach_loop_recorder(self._loop_recorder.under(path))
        # A loop iteration (its number is an int in the path) gets no context:
        # suspending inside a loop is not supported yet, so a call nested
        # below a loop body fails as having no client to ask.
        loop_iteration = any(isinstance(part, int) for part in path)
        if self._memo_context is not None:
            child.attach_memo_context(self._memo_context, (*self._memo_path, *path))
        if self._effect_context is not None and not loop_iteration:
            child.attach_effect_context(
                self._effect_context, (*self._effect_path, *path)
            )
        return child

    async def _execute_agent(
        self, agent_config: AgentConfig, input_data: str
    ) -> tuple[str, ModelInterface | None, bool]:
        """Execute a single agent, routing by type."""
        if isinstance(agent_config, ScriptAgentConfig):
            return await self._script_agent_runner.execute(agent_config, input_data)
        if isinstance(agent_config, LlmAgentConfig):
            return await self._llm_agent_runner.execute(agent_config, input_data)
        if isinstance(agent_config, EnsembleAgentConfig):
            return await self._ensemble_agent_runner.execute(agent_config, input_data)
        if isinstance(agent_config, LoopAgentConfig):
            return await self._loop_agent_runner.execute(agent_config, input_data)
        if isinstance(agent_config, DynamicDispatchAgentConfig):
            return await self._dynamic_dispatch_runner.execute(agent_config, input_data)
        if isinstance(agent_config, ClientEffectAgentConfig):
            return await self._client_effect_runner.execute(agent_config, input_data)
        raise ValueError(
            f"Agent '{agent_config.name}' has unknown type: "
            f"{type(agent_config).__name__}"
        )

    @property
    def execution_coordinator(self) -> AgentExecutionCoordinator:
        """Expose execution coordinator for composition-based callers."""
        return self._execution_coordinator

    def _resolve_ensemble_reference(self, name: str) -> EnsembleConfig:
        """Resolve an ensemble name to its config.

        Searches the project directory, then every configuration tier
        (local, library, global, packaged).
        """
        search_dirs = child_ensemble_search_dirs(
            self._project_dir, self._config_manager
        )
        config = self._ensemble_loader._find_ensemble_in_dirs(name, search_dirs)
        if config is None:
            msg = f"Ensemble '{name}' not found"
            raise FileNotFoundError(msg)
        return config

    def _get_agent_role_description(self, agent_name: str) -> str | None:
        """Get a human-readable role description for an agent."""
        if self._agent_configs is not None:
            for agent_config in self._agent_configs:
                if agent_config.name == agent_name:
                    if (
                        isinstance(agent_config, LlmAgentConfig)
                        and agent_config.model_profile
                    ):
                        return agent_config.model_profile.replace("-", " ").title()
                    return agent_name.replace("-", " ").title()

        return agent_name.replace("-", " ").title()

    def _get_agent_config(self, agent_name: str) -> AgentConfig | None:
        """Look up a sibling agent's own config by name.

        Used by DependencyResolver to tell an ``ensemble:`` dependency
        apart from any other before rendering its terminal responses
        (fail-closed-composition D).
        """
        if self._agent_configs is None:
            return None
        for agent_config in self._agent_configs:
            if agent_config.name == agent_name:
                return agent_config
        return None

    def _terminal_agents_for_ensemble(self, ensemble_ref: str) -> list[str]:
        """Terminal agent names (no dependents) for a referenced ensemble.

        Resolves the same reference EnsembleAgentRunner used to execute
        the child, so the graph matches what actually ran. Shares
        ``terminal_agent_names`` with resolve_deliverable's terminal
        computation (results_processor.py) and the ``ensemble:`` agent's
        own success rule (fail-closed-composition B1), but this caller
        returns every terminal, not the single collapsed deliverable: an
        LLM consumer of an ensemble dependency renders one labeled block
        per terminal agent (fail-closed-composition D). A resolution
        failure yields an empty list; the resolver falls back to the
        child's own results dict.
        """
        try:
            child_config = self._resolve_ensemble_reference(ensemble_ref)
        except FileNotFoundError:
            return []
        return terminal_agent_names(child_config.agents)
