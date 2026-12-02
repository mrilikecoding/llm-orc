"""Per-turn node times, written live (#183, slice A).

The engine reports each node's start and end to a sink (see
``llm_orc.core.execution.node_events``). ``TurnNodeTimes`` is the serve's sink:
it appends one JSON line per event to ``node-times.jsonl`` as it happens,
opening, writing and closing the file for each row, so a turn that is
cancelled, hangs or whose process is killed still leaves every finished node
and the one that was open.

A row is ``{"turn", "t", "path", "event"}``, plus ``elapsed_s`` and ``status``
on an end. ``t`` is seconds since the turn started (monotonic). Only the
``turn_start`` row also carries ``ts``, the turn's UTC wall-clock start (ISO
8601, seconds), so a row's wall-clock time is ``ts + t``. ``path`` is the
node's place from the root run (loop iterations are their own element), and is
``[]`` on the two turn rows (``turn_start``, ``turn_end``). ``elapsed_s`` is
the engine's own measurement around that node or, on ``turn_end``, around the
whole run; none of them is a sum of another. ``turns.jsonl`` carries the same
``turn`` id so the two files join.

Rows do not interleave because each is one ``write`` call on an append-mode
handle, made from the event-loop thread.

This is a measurement only. Nothing in serving reads this file or its numbers
to make a decision. Like ``turns.jsonl`` it is append-only and not capped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_orc.core.config.ensemble_config import EnsembleConfig
from llm_orc.core.execution.ensemble_execution import EnsembleExecutor
from llm_orc.core.execution.node_events import NodePath

logger = logging.getLogger(__name__)


class _NodeTimesFile:
    """The sink: one flushed line per node event."""

    def __init__(self, path: Path, turn_id: str) -> None:
        self._path = path
        self._turn_id = turn_id
        self._started = time.monotonic()
        self._replayed: set[NodePath] = set()

    def start(self, path: NodePath) -> None:
        self._write("start", path)

    def memo_hit(self, path: NodePath) -> None:
        self._replayed.add(path)

    def end(self, path: NodePath, elapsed_s: float, status: str) -> None:
        # a replayed node's row says so, so its near-zero time is not read as
        # a fast model
        extra = {"memo_hit": True} if path in self._replayed else {}
        self._replayed.discard(path)
        self._write("end", path, elapsed_s=elapsed_s, status=status, **extra)

    def turn_start(self) -> None:
        # the one wall-clock stamp: every row's wall time is ts + t
        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._write("turn_start", (), ts=ts)

    def turn_end(self, status: str) -> None:
        elapsed = time.monotonic() - self._started
        self._write("turn_end", (), elapsed_s=elapsed, status=status)

    def _write(self, event: str, path: NodePath, **fields: Any) -> None:
        row: dict[str, Any] = {
            "turn": self._turn_id,
            "t": round(time.monotonic() - self._started, 3),
            "path": list(path),
            "event": event,
        }
        for key, value in fields.items():
            row[key] = round(value, 3) if isinstance(value, float) else value
        # Tracing must never break the serve, so a failed row is dropped.
        try:
            self._append(json.dumps(row) + "\n")
        except Exception:
            logger.debug("node-times row not written", exc_info=True)

    def _append(self, line: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line)


class TurnNodeTimes:
    """One turn's node-times file writer; ``turn_id`` joins ``turns.jsonl``."""

    def __init__(self, root: Path) -> None:
        self.turn_id = uuid.uuid4().hex[:12]
        self._sink = _NodeTimesFile(root / "node-times.jsonl", self.turn_id)

    async def run(
        self, executor: EnsembleExecutor, config: EnsembleConfig, input_data: str
    ) -> dict[str, Any]:
        """``executor.execute`` with node events written live, and a row at
        the turn's start and end (the end in a ``finally``, so a cancelled or
        failed turn still gets one)."""
        executor.attach_node_sink(self._sink)
        self._sink.turn_start()
        status = "failed"
        try:
            result: dict[str, Any] = await executor.execute(config, input_data)
            suspended = result.get("status") == "suspended"
            status = "suspended" if suspended else "completed"
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            self._sink.turn_end(status)
