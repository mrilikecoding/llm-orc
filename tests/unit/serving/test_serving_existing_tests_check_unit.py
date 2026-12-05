"""The existing-tests check's own decisions, with the pytest run stubbed.

The chain pins in ``test_serving_existing_tests_check.py`` run every script
for real. These reach the cases a chain cannot produce on demand: a run with
no verdict on the file as it was, a timeout, a return code pytest gives for
a crash. The module is imported in process: it reads its input and starts
pytest only through ``_pytest``, which each test replaces or calls with a
sandbox of its own.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / ".llm-orc/scripts/agentic_serving"
sys.path.insert(0, str(SCRIPTS))
check_module = importlib.import_module("existing_tests_check")

TARGET = "todo/storage.py"
TEST = "tests/test_storage.py"
GATHER: dict[str, Any] = {
    "target_path": TARGET,
    "prior_status": "known",
    "workspace": {TARGET: "x = 1\n", TEST: "def test_a():\n    pass\n"},
}
EXECUTOR: dict[str, Any] = {"code": "x = 2\n"}
GATE: dict[str, Any] = {"accept": True}
CONTEXT = f"assistant: [read {TEST}]\n  def test_a():\n      pass\n"
Run = tuple[set[str], set[str]] | None


def _sequence(monkeypatch: pytest.MonkeyPatch, *answers: Run) -> list[int]:
    calls: list[int] = []
    queue = list(answers)

    def fake(workspace: dict[str, str], files: list[str]) -> Run:
        calls.append(1)
        return queue.pop(0)

    monkeypatch.setattr(check_module, "_pytest", fake)
    return calls


def _kind(gather: dict[str, Any] = GATHER, gate: dict[str, Any] = GATE) -> str:
    return str(check_module.check(gather, EXECUTOR, gate, CONTEXT)["existing_kind"])


def test_a_before_run_with_no_verdict_is_unchecked_not_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _sequence(monkeypatch, (set(), {f"{TEST}::test_a"}), None)

    assert _kind() == "unchecked"


def test_a_before_run_where_nothing_passed_is_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _sequence(monkeypatch, (set(), {f"{TEST}::test_a"}), (set(), {f"{TEST}::test_a"}))

    assert _kind() == "unchecked"


def test_an_after_run_with_no_verdict_is_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _sequence(monkeypatch, None)

    assert _kind() == "unchecked"
    assert len(calls) == 1


def test_a_timeout_is_no_verdict_and_not_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_ORC_ACCEPT_EXECUTOR_BUDGET", "1")
    slow = "import time\n\n\ndef test_a():\n    time.sleep(30)\n"

    assert check_module._pytest({TEST: slow}, [TEST]) is None


@pytest.mark.parametrize("code", [1, 2, 3, 4])
def test_only_pytest_return_codes_for_a_finished_run_give_a_verdict(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    out = f"FAILED {TEST}::test_a - boom\n"

    def fake_run(*args: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(args, code, stdout=out, stderr="")

    monkeypatch.setattr(check_module.subprocess, "run", fake_run)
    answer = check_module._pytest({TEST: ""}, [TEST])

    assert (answer is None) == (code in (3, 4))


def test_a_run_that_collects_no_tests_has_nothing_to_say() -> None:
    answer = check_module._pytest({TEST: "X = 1\n"}, [TEST])

    assert answer == (set(), set())


def test_an_existing_tests_round_is_never_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _sequence(monkeypatch)

    assert _kind({**GATHER, "existing_tests": True}) == "skipped"
    assert calls == []


@pytest.mark.parametrize("status", ["new", "unknown", ""])
def test_an_edit_of_a_file_not_known_whole_is_never_checked(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    calls = _sequence(monkeypatch)

    assert _kind({**GATHER, "prior_status": status}) == "skipped"
    assert calls == []


def test_a_round_the_gate_did_not_accept_is_never_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _sequence(monkeypatch)

    assert _kind(gate={"accept": False}) == "skipped"
    assert calls == []


def test_a_crash_in_the_node_says_unchecked_and_never_none(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io
    import json

    def boom(*args: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(check_module, "check", boom)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))

    check_module.main()

    answer = json.loads(capsys.readouterr().out)
    assert answer["existing_kind"] == "unchecked"
    assert answer["existing_files"] == ["(a test file)"]
