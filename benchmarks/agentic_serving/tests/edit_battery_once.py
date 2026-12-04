"""Compute an expensive, JSON-able result once per test session.

Under ``pytest -n auto`` a module-scoped fixture runs once per worker. The
battery's oracle runs are about 165 pytest subprocesses, so each worker that
touched the module paid for all of them. This helper makes the first caller
compute under a lock file and every other caller, in any worker, read the
result file instead.

Where it lives: pytest numbers its base temp directory per session
(``pytest-of-<user>/pytest-<N>``). The controller owns that directory and each
xdist worker's own base is a ``popen-gwN`` child of it, so the parent of a
worker's base is the session directory. A serial run uses its own base
directly. A new session gets a new directory, so a result cannot go stale.

Failure is loud: a compute that raises leaves an error file that every waiting
caller turns into a test failure, an unreadable result file fails, and a lock
that is not released within the timeout fails. Missing data never passes.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

WAIT_SECONDS = 600.0
_POLL = 0.1


def session_dir(factory: pytest.TempPathFactory) -> Path:
    base = Path(factory.getbasetemp())
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return base.parent
    return base


def _fail(message: str) -> Any:
    pytest.fail(message, pytrace=False)


def shared_result(
    directory: Path,
    name: str,
    compute: Callable[[], Any],
    *,
    wait_seconds: float = WAIT_SECONDS,
) -> Any:
    """The JSON-able result of ``compute``, computed once in ``directory``."""
    result = directory / f"{name}.json"
    error = directory / f"{name}.error"
    lock = directory / f"{name}.lock"
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return _wait_for(result, error, wait_seconds, name)
    try:
        value = compute()
        tmp = directory / f"{name}.json.part"
        tmp.write_text(json.dumps(value), encoding="utf-8")
        os.replace(tmp, result)
    except BaseException as exc:
        error.write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise
    return value


def _wait_for(result: Path, error: Path, wait_seconds: float, name: str) -> Any:
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if error.exists():
            _fail(f"{name}: the worker that computes it failed: {error.read_text()}")
        if result.exists():
            try:
                return json.loads(result.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                _fail(f"{name}: the shared result is unreadable: {exc}")
        time.sleep(_POLL)
    return _fail(
        f"{name}: waited {wait_seconds:.0f}s for the shared result and the "
        "lock holder never finished"
    )
