"""Shared helpers for tests that run ensembles holding ``client: run`` nodes."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import yaml

from llm_orc.core.config.ensemble_config import EnsembleConfig, EnsembleLoader
from llm_orc.core.execution.effects import EffectContext, EffectRecord
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.core.execution.node_events import NodePath

PICK = json.dumps(
    {"command": "pytest", "args": {"paths": ["tests"]}}, separators=(",", ":")
)
RENDERED = "pytest -q tests"


@dataclass
class RecordingSink:
    """A node event sink that remembers each node's end status."""

    ends: dict[NodePath, str] = field(default_factory=dict)

    def start(self, path: NodePath) -> None:
        return None

    def end(self, path: NodePath, elapsed_s: float, status: str) -> None:
        self.ends[path] = status

    def memo_hit(self, path: NodePath) -> None:
        return None


@dataclass
class Run:
    result: dict[str, Any]
    context: EffectContext | None
    sink: RecordingSink
    saved: list[dict[str, Any]]

    @property
    def results(self) -> dict[str, Any]:
        out: dict[str, Any] = self.result["results"]
        return out

    def status(self, name: str) -> str:
        return str(self.results[name]["status"])


def answer(call_id: str, result: str, *, command: str = RENDERED) -> EffectRecord:
    return EffectRecord(call_id, "run", {"command": command}, result)


def load(ensemble: dict[str, Any], search_dir: Path | None = None) -> EnsembleConfig:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(ensemble, f)
        path = f.name
    try:
        return EnsembleLoader().load_from_file(path)
    finally:
        Path(path).unlink()


def assert_pending_iff_suspended(run: Run) -> None:
    """The invariant: ``pending`` is non-empty exactly when a node is suspended."""
    assert run.context is not None
    suspended = any(
        isinstance(record, dict) and record.get("status") == "suspended"
        for record in run.results.values()
    )
    assert bool(run.context.pending) == suspended


async def run_ensemble(
    ensemble: dict[str, Any],
    context: EffectContext | None,
    *,
    project_dir: Path | None = None,
    check: bool = True,
) -> Run:
    config = load(ensemble)
    executor = ExecutorFactory.create_root_executor(project_dir=project_dir)
    sink = RecordingSink()
    executor.attach_node_sink(sink)
    if context is not None:
        executor.attach_effect_context(context)
    artifacts = Mock()
    saved: list[dict[str, Any]] = []
    artifacts.save_execution_results = Mock(
        side_effect=lambda name, record, **_: saved.append(record)
    )
    with patch.object(executor, "_artifact_manager", artifacts):
        result = await executor.execute(config, "go")
    run = Run(result, context, sink, saved)
    if check and context is not None:
        assert_pending_iff_suspended(run)
    return run


def effect_ensemble(**run_fields: Any) -> dict[str, Any]:
    """pick -> run (effect) -> after, handler; ``alone`` is independent."""
    return {
        "name": "effect-test",
        "description": "a client effect between scripts",
        "agents": [
            {"name": "pick", "script": f"echo '{PICK}'"},
            {"name": "alone", "script": "echo alone"},
            {
                "name": "run",
                "client": "run",
                "command": "${pick.command}",
                "args": "${pick.args}",
                "depends_on": ["pick"],
                **run_fields,
            },
            {"name": "after", "script": "echo after", "depends_on": ["run"]},
            {
                "name": "handler",
                "script": "echo handled",
                "depends_on": ["run"],
                "on_dependency_failure": "run",
            },
        ],
    }
