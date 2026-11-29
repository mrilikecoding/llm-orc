"""A streaming turn keeps its connection alive while the pipeline works (#183).

The coding client aborts a stream that sends no chunk for 300 s. While a
turn has nothing to send, the endpoint writes an SSE comment line at a
fixed interval. These pins drive the ASGI app directly with their own
``receive`` and ``send`` (a disconnect cannot be simulated by TestClient)
and a stub source that counts starts and records cancellation. The
interval is patched to a few milliseconds so the suite never waits.
"""

from __future__ import annotations

import asyncio
import gc
import json
import time
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from llm_orc.core.session.registry import SessionRegistry
from llm_orc.web import server as server_module
from llm_orc.web.api import v1_chat_completions
from llm_orc.web.server import create_app
from llm_orc.web.serving.chunks import (
    ClientToolCall,
    Completion,
    ContentDelta,
    OrchestratorChunk,
    ToolCallInvocation,
)
from llm_orc.web.serving.session_start import SessionContext, SessionStartCache

Message = dict[str, Any]

INTERVAL = 0.02
KEEPALIVE = b": keepalive\n\n"
# Seconds. A run that is not cancelled lasts the 5 s the waits allow, or the
# 30 s the source sleeps; a cancelled one ends within about one interval. The
# bound sits between the two with room for a loaded CI runner (0.5 s was
# crossed there once, at 0.52 s, with a full-process gc.collect() inside).
PROMPT = 2.0


_WRITE = ToolCallInvocation(
    id="w1",
    name="write",
    arguments=json.dumps({"filePath": "f.py", "content": "x = 1\n"}),
)


class _SuspendedSource:
    """Yields one chunk, then would wait; records that its ``finally`` ran."""

    def __init__(self) -> None:
        self.closed = False

    async def run(self, context: SessionContext) -> AsyncIterator[OrchestratorChunk]:
        try:
            yield ContentDelta(content="first")
            await asyncio.sleep(30)
        finally:
            self.closed = True


class _Source:
    """A caller double whose turn takes ``delay`` seconds before it answers."""

    def __init__(
        self, delay: float, fail: bool = False, tool_call: bool = False
    ) -> None:
        self.delay = delay
        self.fail = fail
        self.tool_call = tool_call
        self.starts = 0
        self.cancelled = False
        self.finished = False
        self.stopped = False

    async def run(self, context: SessionContext) -> AsyncIterator[OrchestratorChunk]:
        self.starts += 1
        try:
            await asyncio.sleep(self.delay)
            if self.fail:
                raise RuntimeError("pipeline broke")
            if self.tool_call:
                yield ClientToolCall(tool_calls=(_WRITE,))
            else:
                yield ContentDelta(content="hello ")
                yield ContentDelta(content="world")
                yield Completion(finish_reason="stop")
            self.finished = True
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.stopped = not self.finished


class _Wire:
    """One request's ``receive`` and ``send``.

    ``leave`` makes ``receive`` answer ``http.disconnect``. ``fail_send_after``
    makes ``send`` raise ``OSError`` once that many body messages went out,
    which is what a server does when the socket is gone.
    """

    def __init__(self, stream: bool, fail_send_after: int | None = None) -> None:
        self._body = json.dumps(
            {
                "model": "primary",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream,
            }
        ).encode()
        self._sent_body = False
        self._left = asyncio.Event()
        self._fail_after = fail_send_after
        self.sent: list[Message] = []

    def leave(self) -> None:
        self._left.set()

    async def receive(self) -> Message:
        if not self._sent_body:
            self._sent_body = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self._left.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
        bodies = [m for m in self.sent if m["type"] == "http.response.body"]
        if self._fail_after is not None and len(bodies) >= self._fail_after:
            raise OSError("socket closed")
        self.sent.append(message)

    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent)

    def data_lines(self) -> list[bytes]:
        return [x for x in self.body().split(b"\n\n") if x.startswith(b"data:")]


def _scope(spec_version: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "server": ("testserver", 80),
        "client": ("testclient", 5000),
        "scheme": "http",
    }


@pytest.fixture(autouse=True)
def _tiny_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(v1_chat_completions, "_KEEPALIVE_INTERVAL_SECONDS", INTERVAL)


def _install(monkeypatch: pytest.MonkeyPatch, source: _Source) -> Any:
    registry = SessionRegistry()
    cache = SessionStartCache()
    monkeypatch.setattr(v1_chat_completions, "get_session_registry", lambda: registry)
    monkeypatch.setattr(v1_chat_completions, "get_session_start_cache", lambda: cache)
    monkeypatch.setattr(
        v1_chat_completions, "get_serving_ensemble_caller", lambda: source
    )
    return create_app()


async def _serve(
    app: Any, wire: _Wire, spec_version: str = "2.0"
) -> asyncio.Task[None]:
    return asyncio.create_task(app(_scope(spec_version), wire.receive, wire.send))


async def _run_stream(
    monkeypatch: pytest.MonkeyPatch, delay: float, spec_version: str = "2.0"
) -> tuple[_Wire, _Source]:
    source = _Source(delay)
    wire = _Wire(stream=True)
    task = await _serve(_install(monkeypatch, source), wire, spec_version)
    await asyncio.wait_for(task, timeout=5)
    return wire, source


class TestAKeepAliveFillsTheWait:
    async def test_a_slow_turn_gets_comments_then_the_same_chunks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fast, _ = await _run_stream(monkeypatch, 0)
        slow, _ = await _run_stream(monkeypatch, INTERVAL * 5.5)

        comments = slow.body().count(KEEPALIVE)
        assert comments >= 3
        # Every non-data line of the slow body is a keep-alive; the data
        # lines match the fast run, except the per-stream id and timestamp.
        assert len(slow.data_lines()) == len(fast.data_lines())
        assert [_strip_ids(x) for x in slow.data_lines()] == [
            _strip_ids(x) for x in fast.data_lines()
        ]
        assert slow.body().replace(KEEPALIVE, b"").endswith(b"data: [DONE]\n\n")

    async def test_the_comment_is_exactly_one_sse_comment_line(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slow, _ = await _run_stream(monkeypatch, INTERVAL * 2.5)

        keepalives = [
            m["body"]
            for m in slow.sent
            if m["type"] == "http.response.body" and m["body"].startswith(b":")
        ]
        assert keepalives
        assert set(keepalives) == {b": keepalive\n\n"}

    async def test_the_terminator_still_closes_the_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slow, _ = await _run_stream(monkeypatch, INTERVAL * 2.5)

        assert slow.body().endswith(b"data: [DONE]\n\n")


def _strip_ids(frame: bytes) -> bytes:
    """Drop the per-stream ``id`` and ``created`` so two runs compare."""
    if frame == b"data: [DONE]":
        return frame
    payload = json.loads(frame[len(b"data: ") :])
    payload.pop("id", None)
    payload.pop("created", None)
    return json.dumps(payload).encode()


class TestThePipelineRunsOnce:
    async def test_a_timeout_does_not_cancel_or_restart_the_work(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wire, source = await _run_stream(monkeypatch, INTERVAL * 4.5)

        assert wire.body().count(KEEPALIVE) >= 2
        assert source.starts == 1
        assert not source.cancelled
        assert source.finished


class TestAFastTurnIsUnchanged:
    async def test_no_comment_when_the_turn_ends_inside_the_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(v1_chat_completions, "_KEEPALIVE_INTERVAL_SECONDS", 30.0)

        wire, _ = await _run_stream(monkeypatch, 0)

        bodies = [m["body"] for m in wire.sent if m["type"] == "http.response.body"]
        assert all(b.startswith(b"data: ") for b in bodies if b)
        assert KEEPALIVE not in wire.body()
        assert len(wire.data_lines()) == 5

    def test_the_non_streaming_body_is_the_same_json(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = TestClient(_install(monkeypatch, _Source(INTERVAL * 3)))

        response = client.post(
            "/v1/chat/completions",
            json={"model": "primary", "messages": [{"role": "user", "content": "hi"}]},
        )

        body = response.json()
        assert response.headers["content-type"] == "application/json"
        assert body["choices"] == [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello world"},
                "finish_reason": "stop",
            }
        ]
        assert body["usage"] == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        assert set(body) == {"id", "object", "created", "model", "choices", "usage"}
        assert b": keepalive" not in response.content


class TestAClientThatLeavesStopsTheRun:
    async def test_a_disconnect_cancels_the_run_with_older_asgi(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _Source(30)
        wire = _Wire(stream=True)
        task = await _serve(_install(monkeypatch, source), wire, "2.0")
        await _until(lambda: wire.body().count(KEEPALIVE) >= 1)

        started = time.monotonic()
        wire.leave()
        await asyncio.wait_for(task, timeout=5)
        await _until(lambda: source.stopped)

        assert source.stopped
        assert not source.finished
        assert time.monotonic() - started < PROMPT

    async def test_a_failed_send_cancels_the_run_with_newer_asgi(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _Source(30)
        # The error log keeps the traceback, and with it the stream, alive
        # for the whole test; a server logs the line and drops it.
        monkeypatch.setattr(server_module.logger, "disabled", True)
        # The opener goes out; the first keep-alive send fails.
        wire = _Wire(stream=True, fail_send_after=1)
        app = _install(monkeypatch, source)

        started = time.monotonic()
        try:
            await asyncio.wait_for(app(_scope("2.4"), wire.receive, wire.send), 5)
            outcome = "finished"
        except ClientDisconnect:
            outcome = "disconnected"
        gc.collect()
        assert outcome == "disconnected"
        await _until(lambda: source.stopped)

        assert source.stopped
        assert not source.finished
        assert time.monotonic() - started < PROMPT

    async def test_closing_the_stream_stops_the_run_at_once(self) -> None:
        source = _Source(30)
        stream = v1_chat_completions._stream_completion(
            cast(Any, None), source, model="primary"
        )
        await anext(stream)  # the opener
        assert await anext(stream) == KEEPALIVE

        await stream.aclose()

        # No waiting on garbage collection: the close itself reaches the run.
        assert source.stopped
        assert source.cancelled

    async def test_closing_while_the_source_is_suspended_at_a_yield(self) -> None:
        source = _SuspendedSource()
        stream = v1_chat_completions._stream_completion(
            cast(Any, None), source, model="primary"
        )
        await anext(stream)  # the opener
        assert b"first" in await anext(stream)  # source now rests at its yield

        await stream.aclose()

        assert source.closed


class TestAToolCallTurn:
    async def test_a_slow_tool_call_turn_matches_a_fast_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wires = []
        for delay in (0, INTERVAL * 3.5):
            wire = _Wire(stream=True)
            source = _Source(delay, tool_call=True)
            task = await _serve(_install(monkeypatch, source), wire)
            await asyncio.wait_for(task, timeout=5)
            wires.append(wire)
        fast, slow = wires

        assert slow.body().count(KEEPALIVE) >= 2
        assert KEEPALIVE not in fast.body()
        frames = [_strip_ids(x) for x in slow.data_lines()]
        assert frames == [_strip_ids(x) for x in fast.data_lines()]
        assert json.loads(frames[0])["choices"][0]["delta"] == {"role": "assistant"}
        assert b"tool_calls" in b"".join(frames)
        assert b'"write"' in b"".join(frames)
        assert frames[-1] == b"data: [DONE]"


class TestAPipelineErrorMidTurn:
    async def test_the_error_surfaces_after_keepalives_as_it_does_today(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _Source(INTERVAL * 3.5, fail=True)
        wire = _Wire(stream=True)
        task = await _serve(_install(monkeypatch, source), wire)

        with pytest.raises(RuntimeError, match="pipeline broke"):
            await asyncio.wait_for(task, timeout=5)

        assert wire.body().count(KEEPALIVE) >= 2
        assert b"[DONE]" not in wire.body()
        assert source.starts == 1


async def _until(check: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.005)
