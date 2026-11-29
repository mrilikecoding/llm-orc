"""Loop records: every iteration's node results, kept for the record (#183).

A ``loop:`` node returns only its last iteration's terminal output to its
parent. The run's record (``execution.json``) also keeps what each iteration's
nodes produced, so a refused or accepted round can be read, and replayed,
after the fact.

This is a side channel. The recorder is written to by the loop runner and
read once, when the root run saves its artifact. Nothing here is added to a
node result, a loop response, a carried input or the run's returned result,
so no node and no later turn can read it.

Each iteration is kept as its node results: ``response`` text, ``status``,
``outcome`` and a failed node's ``error`` text per node. A response that is
not text is kept as its JSON text. A node whose response is a child ensemble's result is
kept as that child's own node results (``results``), so nested text is not
double-encoded. Run metadata, usage and the run's input are left out. Text is
capped per text (``RECORD_RESPONSE_CAP``) and per iteration
(``RECORD_ITERATION_CAP``); a cut is always marked, on the node
(``truncated``) and in the text itself. The caps bound the kept text; the
cut markers are extra, so an iteration can exceed its cap by the length of
its markers.

Entries are appended as iterations complete: an inner loop's entries come
before the outer iteration that contains them, and parallel branches
interleave. Order by ``loop`` path and ``iteration``, not by list position.
Recording never fails or changes a run: the loop runner swallows a recording
error.
"""

from __future__ import annotations

import json
from typing import Any

from llm_orc.core.execution.node_events import NodePath

RECORD_RESPONSE_CAP = 20_000
RECORD_ITERATION_CAP = 120_000

_KEPT_FIELDS = ("status", "outcome")
_CHILD_KEYS = frozenset({"ensemble", "status", "results", "metadata"})
_UNSERIALIZABLE = "[response not serializable]"


class LoopRecorder:
    """Collects loop iterations; ``under`` shares the list, extends the path."""

    def __init__(
        self, entries: list[dict[str, Any]] | None = None, prefix: NodePath = ()
    ) -> None:
        self.entries: list[dict[str, Any]] = [] if entries is None else entries
        self._prefix = prefix

    def under(self, path: NodePath) -> LoopRecorder:
        return LoopRecorder(self.entries, (*self._prefix, *path))

    def record(self, loop: str, iteration: int, results: dict[str, Any]) -> None:
        budget = [RECORD_ITERATION_CAP]
        self.entries.append(
            {
                "loop": [*self._prefix, loop],
                "iteration": iteration,
                "results": _nodes(results, budget),
            }
        )


def _nodes(results: dict[str, Any], budget: list[int]) -> dict[str, Any]:
    return {
        name: _node(result, budget)
        for name, result in results.items()
        if isinstance(result, dict)
    }


def _node(result: dict[str, Any], budget: list[int]) -> dict[str, Any]:
    node = {key: result[key] for key in _KEPT_FIELDS if key in result}
    if result.get("error") is not None:
        _keep_text(node, "error", str(result["error"]), budget)
    response = result.get("response")
    child = _child_results(response)
    if child is not None:
        node["results"] = _nodes(child, budget)
    elif isinstance(response, str):
        _keep_text(node, "response", response, budget)
    elif response is not None:
        _keep_text(node, "response", _json_text(response), budget)
    return node


def _json_text(value: Any) -> str:
    """The JSON text of a non-string response; never raises."""
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError, RecursionError):
        return _UNSERIALIZABLE


def _child_results(response: Any) -> dict[str, Any] | None:
    """The node results of a child ensemble's result, if ``response`` is one.

    A child run's result always has ``ensemble``, ``status``, ``results`` and
    ``metadata``, and each of its results is a dict with a ``status``. A model
    answer that merely resembles one is kept as raw text.
    """
    if not isinstance(response, str) or not response.startswith("{"):
        return None
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not _CHILD_KEYS <= parsed.keys():
        return None
    results = parsed["results"]
    if not isinstance(results, dict):
        return None
    if not all(isinstance(r, dict) and "status" in r for r in results.values()):
        return None
    return results


def _keep_text(node: dict[str, Any], field: str, text: str, budget: list[int]) -> None:
    room = max(0, min(RECORD_RESPONSE_CAP, budget[0]))
    if len(text) <= room:
        node[field] = text
        budget[0] -= len(text)
        return
    node[field] = (
        f"{text[:room]}...[truncated: {len(text) - room} of {len(text)} chars omitted]"
    )
    node.setdefault("truncated", {})[f"{field}_chars"] = len(text)
    budget[0] -= room
