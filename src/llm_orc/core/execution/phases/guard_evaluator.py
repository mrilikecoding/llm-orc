"""Guard predicate evaluation for conditional node execution (control-flow).

The `when:` field on an agent is evaluated here against accumulated upstream
results to decide whether a node runs or is skipped at execution time. This is
the conditional-execution primitive: deterministic, no model involvement.
"""

from __future__ import annotations

from typing import Any

from llm_orc.core.execution.outcome import Outcome, is_blocking, outcome_of
from llm_orc.core.execution.phases import predicate
from llm_orc.core.execution.phases.reference import (
    reference_node,
    resolve_reference,
)
from llm_orc.core.execution.utils import dep_name, result_succeeded
from llm_orc.schemas.agent_config import (
    AgentConfig,
    ClientEffectAgentConfig,
    DynamicDispatchAgentConfig,
)


class GuardEvaluator:
    """Decides whether a node runs, given accumulated upstream results."""

    def is_suspended(
        self, agent_config: AgentConfig, results_dict: dict[str, Any]
    ) -> bool:
        """True when a dependency, or a node the ``when:`` or a ``${}``
        reference of the node's command, arguments or dispatch target reads,
        is suspended: the node waits on the same client answer, so it is
        recorded suspended before the cascade rule, ``on_dependency_failure:
        run`` or the predicate apply (a join must not run on partial input,
        nor a guard read an answer that has not arrived)."""
        names = [dep_name(d) for d in agent_config.depends_on]
        if agent_config.when is not None:
            names.extend(self._when_nodes(agent_config.when))
        names.extend(self._reference_nodes(agent_config))
        return any(
            outcome_of(results_dict.get(name)) is Outcome.SUSPENDED for name in names
        )

    @staticmethod
    def _reference_nodes(agent_config: AgentConfig) -> list[str]:
        """Nodes a client node's ``command`` and ``args`` or a dispatch
        node's target read through ``${node.field}``."""
        tokens: list[Any] = []
        if isinstance(agent_config, ClientEffectAgentConfig):
            tokens = [agent_config.command, agent_config.args]
        elif isinstance(agent_config, DynamicDispatchAgentConfig):
            tokens = [agent_config.dispatch]
        nodes = [reference_node(t) for t in tokens if isinstance(t, str)]
        return [node for node in nodes if node is not None]

    @staticmethod
    def _when_nodes(when: str) -> list[str]:
        """Node names a ``when:`` reads; none when it cannot be parsed (the
        predicate's own error surfaces where it is evaluated)."""
        try:
            refs = predicate.references(when)
        except predicate.PredicateError:
            return []
        return [ref.partition(".")[0].partition("[")[0] for ref in refs]

    def should_run(
        self,
        agent_config: AgentConfig,
        results_dict: dict[str, Any],
        base_input: str | None = None,
    ) -> bool:
        cascades = agent_config.on_dependency_failure != "run"
        if cascades and self._no_dependency_succeeded(agent_config, results_dict):
            return False
        when = agent_config.when
        if when is None:
            return True
        # `${input.<field>}` reads the ensemble input, unless a node named
        # `input` has a result: the node wins.
        refs = results_dict
        if base_input is not None and "input" not in results_dict:
            refs = {**results_dict, "input": {"response": base_input}}
        return predicate.evaluate(when, lambda token: resolve_reference(token, refs))

    def dependency_skip_reason(
        self, agent_config: AgentConfig, results_dict: dict[str, Any]
    ) -> str | None:
        """Why a skipped agent's skip should be classified
        ``skipped_by_failure`` rather than ``skipped_by_guard`` (addendum
        2026-09-23): no dependency is ok AND at least one is blocking.
        Names each upstream agent and its status, with error text for a
        failed one. ``None`` when the skip should read as a plain guard
        skip instead — some dependency is ok, or every dependency is
        itself neutral (``skipped_by_guard``, e.g. a chain of `when:`-
        false guards with nothing genuinely failed anywhere in it).

        Deliberately does NOT special-case ``on_dependency_failure: run``
        (S1 fix): a run-marked node that is skipped anyway (its OWN
        `when:` evaluated false) is just as much a lost failure signal
        when its dependencies include a real failure as a plain node's
        rule-1 cascade skip is — the flag only waives the cascade GATE
        (whether the node runs at all via `should_run`), not how a skip
        that happens anyway should be attributed once it does.
        """
        if not self._skip_would_be_by_failure(agent_config, results_dict):
            return None
        named = self.dependency_failure_text(agent_config, results_dict)
        return f"no dependency succeeded: {named}"

    def handled_failure(
        self, agent_config: AgentConfig, results_dict: dict[str, Any]
    ) -> bool:
        """True when the node is about to execute ONLY because
        ``on_dependency_failure: run`` overrode rule 1's cascade (X1) AND
        the cascade it overrode would have been a genuine
        ``skipped_by_failure`` (no dependency ok, at least one blocking)
        — not merely an all-neutral upstream (addendum 2026-09-23: a
        run-marked node whose sole dependency is itself a plain
        `when:`-false guard skip has nothing to "handle"; it is a normal
        run, not a failure handler). The caller
        (``EnsembleExecutor._partition_by_guard``) records this on the
        node's own result once it has one, so ``result_succeeded``
        (``terminal_failure_summary``, this class's own dependency-
        succeeded check, further downstream) does not count its output
        as a succeeded terminal even though it ran and its output is the
        refusal/deliverable.
        """
        if agent_config.on_dependency_failure != "run":
            return False
        return self._skip_would_be_by_failure(agent_config, results_dict)

    def _skip_would_be_by_failure(
        self, agent_config: AgentConfig, results_dict: dict[str, Any]
    ) -> bool:
        """No dependency is ok AND at least one is blocking — the
        addendum's ``skipped_by_failure`` condition, checked independent
        of ``on_dependency_failure`` and of whether the skip (if any)
        came from rule 1's cascade gate or from `when:` evaluating
        false. ``False`` (not by-failure) when every dependency is
        merely neutral, or when there are no dependencies at all."""
        deps = [dep_name(d) for d in agent_config.depends_on]
        if not deps:
            return False
        if self._no_dependency_succeeded(agent_config, results_dict):
            return any(is_blocking(results_dict.get(d)) for d in deps)
        return False

    def dependency_failure_text(
        self, agent_config: AgentConfig, results_dict: dict[str, Any]
    ) -> str:
        """Every dependency's name and status, error text included for a
        failed one — the naming half of ``dependency_skip_reason``,
        factored out so a ``handled_failure`` node (X1: ran anyway via
        ``on_dependency_failure: run``) can carry the SAME text naming
        which real upstream failure it handled, not just its own
        (unremarkable) execution status.
        """
        deps = [dep_name(d) for d in agent_config.depends_on]
        return ", ".join(
            self._dep_status_text(dep, results_dict.get(dep)) for dep in deps
        )

    def _no_dependency_succeeded(
        self, agent_config: AgentConfig, results_dict: dict[str, Any]
    ) -> bool:
        deps = [dep_name(d) for d in agent_config.depends_on]
        return bool(deps) and not any(
            result_succeeded(results_dict.get(d)) for d in deps
        )

    @staticmethod
    def _status_of(result: Any) -> str | None:
        if isinstance(result, dict):
            status = result.get("status")
        else:
            status = getattr(result, "status", None)
        return status if isinstance(status, str) else None

    @staticmethod
    def _error_of(result: Any) -> str | None:
        if isinstance(result, dict):
            error = result.get("error")
        else:
            error = getattr(result, "error", None)
        return error if isinstance(error, str) else None

    @classmethod
    def _dep_status_text(cls, dep: str, result: Any) -> str:
        # A handled_failure dependency's own execution status reads
        # "success" (it ran without incident) — naming it that way here
        # would misreport what actually happened, so it is described by
        # outcome instead, matching utils._terminal_status_text's same
        # "(handled failure)" wording for the same concept.
        if outcome_of(result) is Outcome.HANDLED_FAILURE:
            return f"{dep} (handled failure)"
        status = cls._status_of(result) or "missing"
        error = cls._error_of(result) if status == "failed" else None
        return f"{dep} ({status}: {error})" if error else f"{dep} ({status})"
