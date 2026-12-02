"""Client effects: a node that asks the client of a serve to do something.

A ``client: run`` node cannot run its command itself: the command runs on the
client's machine and the answer arrives in a later request. So the node looks
its call up in a ledger of calls the client has already answered, under an id
that is the same on every run of the same turn. A call with no answer is
recorded as pending and the node is suspended; the run ends cleanly with the
pending calls, and a later run whose ledger holds the answer carries on.

The engine knows kinds and neutral arguments only. Turning a ledger into
messages, and a pending call into a client's tool call, is the serving
caller's job.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from llm_orc.core.execution.node_events import NodePath
from llm_orc.core.execution.outcome import Outcome, outcome_of

ID_PREFIX = "call_fx"
_ID_DIGITS = 24


@dataclass(frozen=True)
class EffectCall:
    """A call the client has been asked to make."""

    id: str
    kind: str
    args: dict[str, Any]


@dataclass(frozen=True)
class EffectRecord:
    """A call the client has answered."""

    id: str
    kind: str
    args: dict[str, Any]
    result: str


@dataclass
class EffectContext:
    """The effect state of one run: answered calls in, pending calls out.

    ``pending`` is non-empty exactly when some node of the run is suspended.
    """

    ledger: dict[str, EffectRecord]
    turn_salt: str
    pending: list[EffectCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.turn_salt, str) or not self.turn_salt:
            msg = "turn_salt must be a non-empty string: it keeps call ids apart"
            raise ValueError(msg)


class EffectPending(Exception):  # noqa: N818 - a signal, not an error
    """The node waits for the client's answer; its call is already pending.

    ``child_result`` is the suspended child run of an ``ensemble:`` or
    ``dispatch:`` node, kept on the node when that run has a failed node, so
    the failure is not lost while the answer is still owed.
    """

    def __init__(self, message: str, child_result: dict[str, Any] | None = None):
        super().__init__(message)
        self.child_result = child_result


def effect_id(salt: str, node_path: NodePath, args: dict[str, Any]) -> str:
    """The id of the call ``node_path`` issues with ``args`` in the turn
    ``salt`` names: the same on every run, different if any of the three is."""
    payload = json.dumps(
        [salt, list(node_path), args], sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return ID_PREFIX + digest[:_ID_DIGITS]


def raise_if_suspended(child_result: dict[str, Any], ensemble: str) -> None:
    """Suspend the parent node when a node of its child run is suspended.

    A suspended record is not a failure, so without this a parent would read
    the child as a success (its terminal has a response of ``None``) or fail
    it for having no successful terminal. The child's pending calls are
    already in the shared context. A child run that also has a failure is
    handed to the exception, so the parent node can keep it.
    """
    results = child_result.get("results", {})
    if any(outcome_of(r) is Outcome.SUSPENDED for r in results.values()):
        msg = f"Ensemble '{ensemble}' waits on calls to the client"
        failed = child_result.get("has_errors") is True
        raise EffectPending(msg, child_result if failed else None)
