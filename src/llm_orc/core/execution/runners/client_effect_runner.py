"""Client-effect runner: ask the client to run a registry command or write a
scratch file, or replay its answer.

The node's fields were resolved at the phase layer. The runner renders a
command through the closed registry (or checks a write's path against its
content's digest), derives the call's id and looks it up in the ledger of
the run's ``EffectContext``. No answer: the call is recorded as pending and
``EffectPending`` suspends the node. A record at the id whose kind or
arguments differ from the call issued fails the node: the id is a hash of the
call, so a different record there is forged or corrupt, and re-issuing the
call under the same id would meet the same record again.
"""

from __future__ import annotations

import json

from llm_orc.core.execution.effect_commands import render, write_digest
from llm_orc.core.execution.effects import (
    EffectCall,
    EffectContext,
    EffectPending,
    effect_id,
)
from llm_orc.core.execution.node_events import NodePath
from llm_orc.models.base import ModelInterface
from llm_orc.schemas.agent_config import ClientEffectAgentConfig


class ClientEffectRunner:
    """Runs ``client:`` nodes against the run's effect context."""

    def __init__(self) -> None:
        self._context: EffectContext | None = None
        self._path: NodePath = ()

    def attach_context(self, context: EffectContext | None, path: NodePath) -> None:
        """Answer from ``context``; ``path`` is where this executor sits, so the
        same node under two parents has two ids."""
        self._context = context
        self._path = path

    async def execute(
        self, agent_config: ClientEffectAgentConfig, input_data: str
    ) -> tuple[str, ModelInterface | None, bool]:
        """The recorded answer as JSON, or suspend the node when there is none.

        Returns:
            Tuple of (JSON result, None, False): no model is involved.
        """
        context = self._context
        if context is None:
            msg = (
                f"Client effect '{agent_config.name}' needs a serving caller "
                "that answers client calls; none is attached to this run"
            )
            raise RuntimeError(msg)
        node_path = (*self._path, agent_config.name)
        if agent_config.client == "write":
            call = self._write_call(agent_config, context, node_path)
        else:
            call = self._run_call(agent_config, context, node_path)
        record = context.ledger.get(call.id)
        if record is None:
            context.pending.append(call)
            msg = f"Client effect '{agent_config.name}' waits for {call.id}"
            raise EffectPending(msg)
        if record.kind != call.kind or record.args != call.args:
            msg = (
                f"Client effect '{agent_config.name}': the recorded result at "
                f"{call.id} does not match the call that was issued"
            )
            raise ValueError(msg)
        shown = "path" if call.kind == "write" else "command"
        done = {"done": True, shown: call.args[shown], "output": record.result}
        return json.dumps(done), None, False

    @staticmethod
    def _run_call(
        agent_config: ClientEffectAgentConfig,
        context: EffectContext,
        node_path: NodePath,
    ) -> EffectCall:
        command = agent_config.command_resolved
        if not isinstance(command, str):
            msg = (
                f"Client effect '{agent_config.name}': command "
                f"{agent_config.command!r} did not resolve to a name"
            )
            raise ValueError(msg)
        args = agent_config.args_resolved
        if not isinstance(args, dict):
            msg = (
                f"Client effect '{agent_config.name}': args "
                f"{agent_config.args!r} did not resolve to a mapping"
            )
            raise ValueError(msg)
        call_args = {"command": render(command, args)}
        call_id = effect_id(context.turn_salt, context.nonce, node_path, call_args)
        return EffectCall(call_id, "run", call_args)

    @staticmethod
    def _write_call(
        agent_config: ClientEffectAgentConfig,
        context: EffectContext,
        node_path: NodePath,
    ) -> EffectCall:
        path = agent_config.path_resolved
        content = agent_config.content_resolved
        digest = write_digest(path, content)
        call_args = {"path": path, "sha256": digest}
        call_id = effect_id(context.turn_salt, context.nonce, node_path, call_args)
        return EffectCall(call_id, "write", call_args, content)
