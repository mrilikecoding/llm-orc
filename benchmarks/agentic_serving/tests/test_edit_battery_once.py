"""The compute-once helper the battery's slow fixtures use."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from benchmarks.agentic_serving.tests import edit_battery_once as once


def test_many_callers_compute_once_and_all_get_the_value(tmp_path: Path) -> None:
    calls: list[int] = []

    def compute() -> dict[str, int]:
        calls.append(1)
        return {"x": 1}

    with ThreadPoolExecutor(max_workers=6) as pool:
        got = list(
            pool.map(lambda _: once.shared_result(tmp_path, "r", compute), range(6))
        )
    assert got == [{"x": 1}] * 6
    assert len(calls) == 1


def test_a_failed_compute_fails_the_waiters_loudly(tmp_path: Path) -> None:
    def boom() -> int:
        raise RuntimeError("no oracle")

    with pytest.raises(RuntimeError):
        once.shared_result(tmp_path, "r", boom)
    with pytest.raises(pytest.fail.Exception, match="no oracle"):
        once.shared_result(tmp_path, "r", lambda: 1, wait_seconds=2)


def test_an_unreadable_result_file_fails(tmp_path: Path) -> None:
    (tmp_path / "r.lock").write_text("")
    (tmp_path / "r.json").write_text("{not json")
    with pytest.raises(pytest.fail.Exception, match="unreadable"):
        once.shared_result(tmp_path, "r", lambda: 1, wait_seconds=2)


def test_a_stuck_lock_times_out_with_a_message(tmp_path: Path) -> None:
    (tmp_path / "r.lock").write_text("")
    with pytest.raises(pytest.fail.Exception, match="never finished"):
        once.shared_result(tmp_path, "r", lambda: 1, wait_seconds=0.3)
