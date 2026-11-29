"""Single-test mode for the accept-gate runner (per-test isolation,
seat-quality design 2026-07-09). Driven via subprocess exactly as
accept_executor.py invokes it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
RUNNER = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_executor_runner.py"

CODE = "todos = []\ndef add(item):\n    todos.append(item)\n"
LEAKY_TESTS = (
    "def test_one():\n    add('a')\n    assert len(todos) == 1\n"
    "def test_two():\n    add('a')\n    add('b')\n    assert len(todos) == 2\n"
)


def _run(code: str, tests: str, tmp: Path, only: str | None = None) -> dict[str, Any]:
    (tmp / "solution.py").write_text(code)
    (tmp / "tests.py").write_text(tests)
    argv = [
        sys.executable,
        str(RUNNER),
        str(tmp / "solution.py"),
        str(tmp / "tests.py"),
    ]
    if only is not None:
        argv += ["--only", only]
    out = subprocess.run(argv, capture_output=True, text=True, cwd=tmp, check=True)
    result: dict[str, Any] = json.loads(out.stdout)
    return result


def test_only_runs_exactly_the_named_test(tmp_path: Path) -> None:
    verdict = _run(CODE, LEAKY_TESTS, tmp_path, only="test_two")
    assert verdict["n_tests"] == 1
    assert verdict["tests_pass"] is True  # fresh namespace: no leaked 'a'


def test_only_unknown_name_reports_zero_tests(tmp_path: Path) -> None:
    verdict = _run(CODE, LEAKY_TESTS, tmp_path, only="test_missing")
    assert verdict["n_tests"] == 0
    assert verdict["tests_pass"] is False


def test_no_flag_keeps_legacy_whole_run(tmp_path: Path) -> None:
    verdict = _run(CODE, LEAKY_TESTS, tmp_path)
    assert verdict["n_tests"] == 2
    assert verdict["tests_pass"] is False  # the shared-state leak, as today


def test_pytest_raises_did_not_raise_reports_as_failure_not_crash(
    tmp_path: Path,
) -> None:
    """pytest.fail's Failed derives from BaseException, so the repaired
    pytest.raises form (test-repair round 2) crashed the runner child on
    DID NOT RAISE instead of reporting a clean per-test failure — a
    fail-closed defect that starved the retry round of evidence
    (validation replay turn6_sv5 r1, 2026-07-10)."""
    code = "def load_todos():\n    return []\n"
    tests = (
        "import pytest\n\n"
        "def test_missing_file_raises():\n"
        "    with pytest.raises(FileNotFoundError):\n"
        "        load_todos()\n"
    )
    verdict = _run(code, tests, tmp_path)
    assert verdict["tests_pass"] is False
    assert verdict["n_tests"] == 1
    assert "DID NOT RAISE" in verdict["report"]
    assert "runner crashed" not in verdict["report"]


def _run_raw(code: str, tests: str, tmp: Path) -> subprocess.CompletedProcess[str]:
    (tmp / "solution.py").write_text(code)
    (tmp / "tests.py").write_text(tests)
    argv = [
        sys.executable,
        str(RUNNER),
        str(tmp / "solution.py"),
        str(tmp / "tests.py"),
    ]
    return subprocess.run(argv, capture_output=True, text=True, cwd=tmp, check=False)


# #84: pytest reports a test that raises SystemExit as FAILED (`FAILED
# test_a - SystemExit: 2`, also for sys.exit(0)), and the run goes on. A
# module that exits while it loads is no test result: pytest stops with an
# INTERNALERROR and runs nothing. The runner matches both.
EXITING_TESTS = (
    "import sys\n"
    "def test_exits_two():\n    sys.exit(2)\n"
    "def test_exits_zero():\n    sys.exit(0)\n"
    "def test_after():\n    assert True\n"
)


def test_a_test_that_exits_is_a_failed_test_and_the_rest_still_run(
    tmp_path: Path,
) -> None:
    verdict = _run("", EXITING_TESTS, tmp_path)

    assert verdict["tests_pass"] is False
    assert verdict["n_tests"] == 3
    assert "test_exits_two: SystemExit: 2" in verdict["report"]
    assert "test_exits_zero: SystemExit: 0" in verdict["report"]
    assert "test_after" not in verdict["report"]


def test_an_exit_zero_is_never_a_pass_in_one_child_mode(tmp_path: Path) -> None:
    verdict = _run("", EXITING_TESTS, tmp_path, only="test_exits_zero")

    assert verdict["tests_pass"] is False
    assert verdict["n_tests"] == 1
    assert _run("", EXITING_TESTS, tmp_path, only="test_after")["tests_pass"] is True


def test_the_verdict_is_written_once_through_its_own_channel(tmp_path: Path) -> None:
    done = _run_raw("", EXITING_TESTS, tmp_path)

    assert done.returncode == 0
    assert len(done.stdout.strip().splitlines()) == 1
    assert json.loads(done.stdout)["tests_pass"] is False


def test_a_testcase_method_that_exits_is_a_failed_test(tmp_path: Path) -> None:
    tests = (
        "import sys, unittest\n"
        "class T(unittest.TestCase):\n"
        "    def test_exits(self):\n        sys.exit(2)\n"
        "    def test_after(self):\n        self.assertTrue(True)\n"
    )
    verdict = _run("", tests, tmp_path)

    assert verdict["tests_pass"] is False
    assert verdict["n_tests"] == 2
    assert "SystemExit: 2" in verdict["report"]


def test_an_exit_while_the_tests_load_still_ends_the_run(tmp_path: Path) -> None:
    done = _run_raw("", "import sys\nsys.exit(3)\ndef test_x():\n    pass\n", tmp_path)

    assert done.returncode == 3
    assert done.stdout.strip() == ""


def test_an_exit_while_the_code_loads_still_ends_the_run(tmp_path: Path) -> None:
    done = _run_raw("import sys\nsys.exit(0)\n", "def test_x():\n    pass\n", tmp_path)

    assert done.stdout.strip() == ""


def test_a_keyboard_interrupt_in_a_test_still_ends_the_run(tmp_path: Path) -> None:
    tests = "def test_x():\n    raise KeyboardInterrupt\n"
    done = _run_raw("", tests, tmp_path)

    assert done.returncode != 0
    assert done.stdout.strip() == ""
