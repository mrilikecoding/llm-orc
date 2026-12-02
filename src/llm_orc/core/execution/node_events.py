"""Node events: a live report of when each node starts and ends (#183).

The engine reports to a sink, if one is attached, at the one place every
node passes through. Timing never rides in results: nothing here is added to
a node result, a dependency record, run metadata or a loop response, so it
cannot leak into a script's input or a cache key, and a run that fails or is
cancelled has already reported every node that finished and the one that was
open.

``path`` names where a node sits: node names from the root run down, with a
loop's iteration number as its own element, e.g.
``("seat", "round", 1, "dispatch", "code_writer")``. ``elapsed_s`` is
``time.monotonic()`` at the end minus at the start, measured around that
node's own execution by the engine; it is never derived from model usage or
summed from children. ``status`` is ``success``, ``failed`` or ``cancelled``.
"""

from __future__ import annotations

from typing import Protocol

NodePath = tuple[str | int, ...]


class NodeEventSink(Protocol):
    """Receives a node's start and end as they happen."""

    def start(self, path: NodePath) -> None: ...

    def end(self, path: NodePath, elapsed_s: float, status: str) -> None: ...

    def memo_hit(self, path: NodePath) -> None:
        """The node at ``path`` was answered from the model node memo; called
        after its ``start`` and before its ``end``. Its ``elapsed_s`` is the
        time to replay it, not the time its model takes."""
        ...
