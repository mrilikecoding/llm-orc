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
import re
from dataclasses import dataclass, field
from typing import Any

from llm_orc.core.execution.node_events import NodePath
from llm_orc.core.execution.outcome import Outcome, outcome_of

# An id is the prefix, the caller's nonce, then a digest of the call:
# ``call_fx`` + 12 + 20 = 39 characters. The total is kept under 40 as a
# precaution; the real client's tolerance for id length is checked live. The
# nonce sits at a fixed place so a caller can read it back from an id without
# knowing anything else.
ID_PREFIX = "call_fx"
NONCE_LENGTH = 12
_ID_DIGITS = 20
_NONCE = re.compile(rf"[0-9a-f]{{{NONCE_LENGTH}}}")
_ID = re.compile(rf"{ID_PREFIX}([0-9a-f]{{{NONCE_LENGTH}}})[0-9a-f]{{{_ID_DIGITS}}}")


@dataclass(frozen=True)
class EffectCall:
    """A call the client has been asked to make.

    ``content`` is what a ``write`` carries to the client; it is not part of
    the call's arguments (the id covers its digest). ``listed`` is the call as
    the root run's result shows it to its caller; ``recorded`` is the call as
    a saved record, a trace or a child run's result holds it, with no content.
    The node that produced the bundle text keeps it in its own response.
    """

    id: str
    kind: str
    args: dict[str, Any]
    content: str | None = field(default=None, repr=False)

    def recorded(self) -> dict[str, Any]:
        """``{id, kind, command}`` for a run, ``{id, kind, path}`` for a write."""
        if self.kind == "write":
            return {"id": self.id, "kind": self.kind, "path": self.args.get("path")}
        return {"id": self.id, "kind": self.kind, "command": self.args.get("command")}

    def listed(self) -> dict[str, Any]:
        """The recorded form, plus the content a write is to send."""
        listing = self.recorded()
        if self.kind == "write":
            listing["content"] = self.content
        return listing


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

    ``nonce`` is an opaque token of ``NONCE_LENGTH`` lowercase hex characters
    that the caller supplies; it is carried in every call id this run makes.
    ``pending`` is non-empty exactly when some node of the run is suspended.
    """

    ledger: dict[str, EffectRecord]
    turn_salt: str
    nonce: str
    pending: list[EffectCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.turn_salt, str) or not self.turn_salt:
            msg = "turn_salt must be a non-empty string: it keeps call ids apart"
            raise ValueError(msg)
        _check_nonce(self.nonce)


class EffectPending(Exception):  # noqa: N818 - a signal, not an error
    """The node waits for the client's answer; its call is already pending.

    ``child_result`` is the suspended child run of an ``ensemble:`` or
    ``dispatch:`` node. The node keeps it as its response, so what the child's
    other nodes returned (and any failure among them) is not lost while the
    answer is still owed.
    """

    def __init__(self, message: str, child_result: dict[str, Any] | None = None):
        super().__init__(message)
        self.child_result = child_result


def _check_nonce(nonce: Any) -> None:
    if not isinstance(nonce, str) or not _NONCE.fullmatch(nonce):
        msg = f"nonce must be {NONCE_LENGTH} lowercase hex characters, not {nonce!r}"
        raise ValueError(msg)


def effect_id(salt: str, nonce: str, node_path: NodePath, args: dict[str, Any]) -> str:
    """The id of the call ``node_path`` issues with ``args`` in the turn
    ``salt`` and ``nonce`` name: the same on every run, different if any of
    the four is. The nonce is in the id and in what the digest covers."""
    _check_nonce(nonce)
    payload = json.dumps(
        [salt, nonce, list(node_path), args], sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return ID_PREFIX + nonce + digest[:_ID_DIGITS]


def nonce_of(call_id: Any) -> str | None:
    """The nonce in an id ``effect_id`` made, or None for any other string."""
    match = _ID.fullmatch(call_id) if isinstance(call_id, str) else None
    return match.group(1) if match else None


def raise_if_suspended(child_result: dict[str, Any], ensemble: str) -> None:
    """Suspend the parent node when a node of its child run is suspended.

    A suspended record is not a failure, so without this a parent would read
    the child as a success (its terminal has a response of ``None``) or fail
    it for having no successful terminal. The child's pending calls are
    already in the shared context. The child run is always handed to the
    exception, so the parent node keeps what the child's nodes returned, as a
    completed child's node does.
    """
    results = child_result.get("results", {})
    if any(outcome_of(r) is Outcome.SUSPENDED for r in results.values()):
        msg = f"Ensemble '{ensemble}' waits on calls to the client"
        raise EffectPending(msg, child_result)
