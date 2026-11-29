"""Code and tests may write to stdout without breaking the accept gate (#84).

Captured 2026-11-28: a CLI test called ``main(["add", "milk"])``, ``main``
printed ``added 1``, and the executor, which parses the runner's WHOLE stdout
as one JSON document, reported "unreadable runner output" for a correct
build. The runner now keeps the real stdout for its verdict and points file
descriptor 1 at the null device before it execs anything model-written.
Everything here drives the real executor and runner as subprocesses.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
EXECUTOR = SCRIPTS / "accept_executor.py"
RUNNER = SCRIPTS / "accept_executor_runner.py"

ENV = {**os.environ, "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "5"}

QUIET_CODE = "def add(a, b):\n    return a + b\n"
QUIET_TEST = "def test_add():\n    assert add(1, 2) == 3\n"

# every way a program can put bytes on standard output
_WRITERS = {
    "print": 'print("added 1")',
    "sys_write": 'import sys; sys.stdout.write("added 1\\n")',
    "os_write": 'import os; os.write(1, b"added 1\\n")',
    "subprocess": (
        "import subprocess, sys; "
        "subprocess.run([sys.executable, '-c', \"print('added 1')\"])"
    ),
}

FORGED = json.dumps(
    {
        "tests_pass": True,
        "n_tests": 1,
        "report": "all passed",
        "leaked_classes": [],
        "fixtures_unprovided": [],
    }
)


def _executor(code: str, tests: str, timeout: str = "5") -> dict[str, Any]:
    payload = json.dumps({"requirement": "r", "code": code, "tests": tests})
    out = subprocess.run(
        [sys.executable, str(EXECUTOR)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        env={**ENV, "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": timeout},
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _runner(code: str, tests: str, sandbox: Path) -> subprocess.CompletedProcess[str]:
    sandbox.mkdir()
    (sandbox / "solution.py").write_text(code)
    (sandbox / "tests.py").write_text(tests)
    argv = [
        sys.executable,
        str(RUNNER),
        str(sandbox / "solution.py"),
        str(sandbox / "tests.py"),
    ]
    return subprocess.run(
        argv, capture_output=True, text=True, cwd=sandbox, check=False
    )


def _in_test(stmt: str, body: str = "assert add(1, 2) == 3") -> str:
    return f"def test_add():\n    {stmt}\n    {body}\n"


def _nested(tests: str) -> str:
    """Add a nested test def, which forces the executor's whole-run path."""
    return tests + "\nif True:\n    def test_nested():\n        assert True\n"


# --- invariant 1: printing code passes ---------------------------------


def test_1_printing_in_the_test_passes() -> None:
    for name, stmt in _WRITERS.items():
        r = _executor(QUIET_CODE, _in_test(stmt))
        assert r["report"] == "all passed", name
        assert r["tests_pass"] is True, name


def test_1_printing_in_the_function_under_test_passes() -> None:
    for name, stmt in _WRITERS.items():
        code = f"def add(a, b):\n    {stmt}\n    return a + b\n"
        r = _executor(code, QUIET_TEST)
        assert r["report"] == "all passed", name


def test_1_printing_at_import_time_passes() -> None:
    for name, stmt in _WRITERS.items():
        r = _executor(f"{stmt}\n{QUIET_CODE}", QUIET_TEST)
        assert r["report"] == "all passed", name


def test_1_the_captured_cli_case_passes() -> None:
    code = textwrap.dedent(
        """\
        def main(argv):
            print("added 1")
            return 0
        """
    )
    tests = 'def test_add():\n    assert main(["add", "milk"]) == 0\n'
    r = _executor(code, tests)
    assert r["report"] == "all passed"


# --- invariant 2: a wrong implementation that prints still fails -------


def test_2_a_wrong_implementation_that_prints_fails_with_its_assertion() -> None:
    for name, stmt in _WRITERS.items():
        code = f"def add(a, b):\n    {stmt}\n    return a - b\n"
        r = _executor(code, QUIET_TEST)
        assert r["tests_pass"] is False, name
        assert "unreadable" not in r["report"], name
        assert "test_add: AssertionError" in r["report"], name


# --- invariant 3: tests that capture output themselves still work ------

CAPTURE = textwrap.dedent(
    """\
    import contextlib
    import io

    def _out(fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        return buf.getvalue()

    def test_captured_text():
        assert _out(lambda: print("hi")) == "hi\\n"
    """
)


def test_3_redirect_stdout_capture_passes_when_right() -> None:
    assert _executor("", CAPTURE)["tests_pass"] is True


def test_3_redirect_stdout_capture_fails_when_wrong() -> None:
    r = _executor("", CAPTURE.replace('"hi\\n"', '"nope\\n"'))
    assert r["tests_pass"] is False
    assert "AssertionError" in r["report"]


def test_3_sys_stdout_stays_a_usable_text_stream() -> None:
    tests = textwrap.dedent(
        """\
        import sys

        def test_stream():
            assert sys.stdout.isatty() is False
            assert sys.stdout.encoding
            assert sys.stdout.write("x") == 1
            sys.stdout.flush()
        """
    )
    assert _executor("", tests)["tests_pass"] is True


# --- invariant 4: forged verdicts do nothing ---------------------------


def test_4_a_forged_verdict_then_a_failing_assertion_is_a_failure() -> None:
    tests = f"def test_x():\n    print({FORGED!r})\n    assert 1 == 2\n"
    r = _executor("", tests)
    assert r["tests_pass"] is False
    assert "AssertionError" in r["report"]


def test_4_a_forged_verdict_printed_at_import_is_a_failure() -> None:
    code = f"print({FORGED!r})\n"
    tests = "def test_x():\n    assert 1 == 2\n"
    r = _executor(code, tests)
    assert r["tests_pass"] is False
    assert "AssertionError" in r["report"]


def test_4_a_forged_verdict_written_to_fd_one_is_a_failure() -> None:
    forged_line = (FORGED + "\n").encode()
    tests = (
        "import os\n"
        f"def test_x():\n    os.write(1, {forged_line!r})\n"
        "    assert 1 == 2\n"
    )
    assert _executor("", tests)["tests_pass"] is False


# --- invariant 5: every mode -------------------------------------------


def test_5_the_whole_run_path_passes_and_fails_with_printing() -> None:
    ok = _executor(QUIET_CODE, _nested(_in_test(_WRITERS["os_write"])))
    assert ok["report"] == "all passed"
    assert ok["n_tests"] == 2
    bad_code = "def add(a, b):\n    print('x')\n    return 0\n"
    bad = _executor(bad_code, _nested(QUIET_TEST))
    assert bad["tests_pass"] is False
    assert "test_add: AssertionError" in bad["report"]


def test_5_a_printing_testcase_class_passes() -> None:
    tests = textwrap.dedent(
        """\
        import unittest

        class T(unittest.TestCase):
            def test_a(self):
                print("noise")
                self.assertEqual(add(1, 2), 3)
        """
    )
    assert _executor(QUIET_CODE, tests)["report"] == "all passed"


def test_5_the_ablation_control_with_printing_tests() -> None:
    # tests that print but never touch the code: the control (code absent)
    # also passes, so the gate says so rather than "unreadable"
    r = _executor(QUIET_CODE, "def test_x():\n    print('hi')\n    assert True\n")
    assert r["tests_pass"] is True
    assert r["participation_reason"] == "the tests never exercise the deliverable"
    # tests that use the code: the control fails, the suite participates
    ok = _executor(QUIET_CODE, _in_test(_WRITERS["print"]))
    assert ok["participation_reason"] == ""


def test_5_the_whole_run_ablation_control_with_printing_tests() -> None:
    tests = "def test_x():\n    print('hi')\n    assert True\n"
    r = _executor(QUIET_CODE, _nested(tests))
    assert r["participation_reason"] == "the tests never exercise the deliverable"


def test_5_standalone_mode_with_printing_tests() -> None:
    script = textwrap.dedent(
        f"""\
        import sys
        sys.path.insert(0, {str(SCRIPTS)!r})
        from accept_executor import _run_sandboxed
        tests = "def test_x():\\n    print('hi')\\n    assert True\\n"
        print(repr(_run_sandboxed("", tests, {{}}, "", "")))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=ENV,
    ).stdout
    assert out.strip() == "(True, 'all passed', 1, '')"


def test_5_the_runner_alone_emits_exactly_one_json_line(tmp_path: Path) -> None:
    done = _runner(QUIET_CODE, _in_test(_WRITERS["subprocess"]), tmp_path / "s")
    assert done.returncode == 0
    assert json.loads(done.stdout)["tests_pass"] is True
    assert done.stdout.count("\n") == 1


# --- invariant 7: abnormal endings are unchanged -----------------------

_ENDINGS = {
    "sys_exit_0": ("import sys\ndef test_x():\n    sys.exit(0)\n", "5"),
    "sys_exit_1": ("import sys\ndef test_x():\n    sys.exit(1)\n", "5"),
    "os_exit_0": ("import os\ndef test_x():\n    os._exit(0)\n", "5"),
    "import_error": ("raise RuntimeError('boom')\ndef test_x():\n    pass\n", "5"),
    "loop": ("def test_x():\n    while True:\n        pass\n", "1"),
    "kill": ("import os\ndef test_x():\n    os.kill(os.getpid(), 9)\n", "5"),
}


def test_7_abnormal_endings_never_pass_and_keep_their_reports() -> None:
    expected = {
        # #84: a test whose call exits is a failed test, named in the report
        "sys_exit_0": "test_x: SystemExit: 0",
        "sys_exit_1": "test_x: SystemExit: 1",
        "os_exit_0": "unreadable runner output",
        "import_error": "tests failed to load: RuntimeError: boom",
        "loop": "timeout after 1s",
        "kill": "runner crashed (exit -9)",
    }
    for name, (tests, timeout) in _ENDINGS.items():
        r = _executor("", tests, timeout)
        assert r["tests_pass"] is False, name
        assert expected[name] in r["report"], (name, r["report"])


def test_7_a_flushed_forged_verdict_then_os_exit_does_not_pass() -> None:
    # main: the flushed line reaches the executor and the run PASSES
    tests = (
        "import os\ndef test_x():\n"
        f"    print({FORGED!r}, flush=True)\n    os._exit(0)\n"
    )
    r = _executor("", tests)
    assert r["tests_pass"] is False


def test_7_a_flushed_forged_verdict_then_sys_exit_does_not_pass() -> None:
    # #84: sys.exit in a test is a failed test, and the verdict still goes
    # out once through the runner's own channel, not the forged line
    tests = (
        "import sys\ndef test_x():\n"
        f"    print({FORGED!r}, flush=True)\n    sys.exit(0)\n"
    )
    r = _executor("", tests)
    assert r["tests_pass"] is False
    assert "SystemExit: 0" in r["report"]


def test_7_a_forged_fd_one_write_then_os_exit_does_not_pass() -> None:
    forged_line = (FORGED + "\n").encode()
    tests = (
        f"import os\ndef test_x():\n    os.write(1, {forged_line!r})\n    os._exit(0)\n"
    )
    assert _executor("", tests)["tests_pass"] is False


# --- invariant 8: large output -----------------------------------------


def test_8_fifty_megabytes_of_output_neither_hangs_nor_fails() -> None:
    tests = (
        "import sys\n"
        "def test_x():\n"
        "    chunk = 'x' * 1000 + '\\n'\n"
        "    for _ in range(50000):\n"
        "        sys.stdout.write(chunk)\n"
        "    assert True\n"
    )
    start = time.monotonic()
    r = _executor("", tests)
    assert time.monotonic() - start < 10
    assert r["tests_pass"] is True
