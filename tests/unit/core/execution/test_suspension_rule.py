"""The suspension rule: a node with a suspended dependency is suspended
before the cascade rule, ``on_dependency_failure: run`` and ``when:`` apply."""

from __future__ import annotations

from typing import Any

import pytest

from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.core.execution.outcome import Outcome, outcome_of, stamp_outcome
from llm_orc.schemas.agent_config import AgentConfig, ScriptAgentConfig


def _node(name: str, **fields: Any) -> AgentConfig:
    return ScriptAgentConfig(name=name, script="echo hi", **fields)


def _suspended() -> dict[str, Any]:
    return stamp_outcome({"response": None, "status": "suspended"})


def _succeeded(response: str = '{"ok": true}') -> dict[str, Any]:
    return stamp_outcome({"response": response, "status": "success"})


def _partition(
    agents: list[AgentConfig], results: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    executor = ExecutorFactory.create_root_executor()
    active, _handled = executor._partition_by_guard(agents, results, "go")
    return [a.name for a in active], results


class TestSuspensionRule:
    def test_join_with_one_succeeded_and_one_suspended_is_suspended(self) -> None:
        join = _node("join", depends_on=["a", "b"])
        results = {"a": _succeeded(), "b": _suspended()}
        active, results = _partition([join], results)
        assert active == []
        assert outcome_of(results["join"]) is Outcome.SUSPENDED
        assert results["join"]["status"] == "suspended"
        assert results["join"]["has_errors"] is False

    def test_on_dependency_failure_run_does_not_override(self) -> None:
        handler = _node("h", depends_on=["a"], on_dependency_failure="run")
        active, results = _partition([handler], {"a": _suspended()})
        assert active == []
        assert outcome_of(results["h"]) is Outcome.SUSPENDED

    def test_when_node_is_suspended_and_predicate_is_not_evaluated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_args: Any, **_kwargs: Any) -> bool:
            raise AssertionError("predicate evaluated")

        monkeypatch.setattr(
            "llm_orc.core.execution.phases.guard_evaluator.predicate.evaluate", boom
        )
        guarded = _node("g", depends_on=["a"], when="${a.ok}")
        active, results = _partition([guarded], {"a": _suspended()})
        assert active == []
        assert outcome_of(results["g"]) is Outcome.SUSPENDED

    def test_when_reading_a_suspended_node_it_does_not_depend_on(self) -> None:
        guarded = _node("g", depends_on=["a"], when="${s.ok}")
        results = {"a": _succeeded(), "s": _suspended()}
        active, results = _partition([guarded], results)
        assert active == []
        assert outcome_of(results["g"]) is Outcome.SUSPENDED

    def test_node_without_a_suspended_dependency_is_unaffected(self) -> None:
        ok = _node("n", depends_on=["a"], when="${a.ok}")
        active, results = _partition([ok], {"a": _succeeded()})
        assert active == ["n"]
        assert "n" not in results

    def test_guard_false_without_suspension_still_skips(self) -> None:
        guarded = _node("g", depends_on=["a"], when="${a.ok}")
        done = _succeeded('{"ok": false}')
        active, results = _partition([guarded], {"a": done})
        assert active == []
        assert results["g"]["status"] == "skipped"

    def test_suspension_is_transitive_through_a_chain(self) -> None:
        agents = [_node("b", depends_on=["a"]), _node("c", depends_on=["b"])]
        executor = ExecutorFactory.create_root_executor()
        results: dict[str, Any] = {"a": _suspended()}
        executor._partition_by_guard([agents[0]], results, "go")
        executor._partition_by_guard([agents[1]], results, "go")
        assert outcome_of(results["b"]) is Outcome.SUSPENDED
        assert outcome_of(results["c"]) is Outcome.SUSPENDED
