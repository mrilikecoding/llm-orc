#!/usr/bin/env python3
"""write-tests whole-file node: the generated test file, run as one file.

The executor runs each test in its own process, so tests that share
module-level state (a list in the workspace module, a file on disk) pass one
by one and fail when the file runs as a whole. Captured twice live
(2026-11-29): the file shipped and was red in the workspace. Before a test
file ships, this node runs it once under real pytest in the executor's
sandbox: the workspace materialized the way the executor does it, the tests
as one file at the sandbox root, the executor's child environment.

It runs only when the executor passed. Fail closed: pytest that cannot run,
a timeout, a crash, output that does not parse, or no tests collected are all
``whole_file_pass: false`` with a plain reason. The report names failing
tests and the pytest summary line, and is path-free by construction.

Isolation and limits, each measured:

- the run always uses the sandbox's own empty configuration (``-c`` and
  ``--rootdir``), so neither a ``pytest.ini``, ``tox.ini``, ``setup.cfg`` or
  ``pyproject.toml`` the workspace carries nor one above the sandbox can
  change the verdict (``--cov`` with plugin autoload off is a usage error that
  would refuse every file for that repo). The workspace files are still
  materialized as shown. The repo's own options are not applied here; the
  client's run remains the judge. A ``conftest.py`` is honoured on purpose.
- plugin autoload is off, so the verdict depends on pytest alone, not on
  which plugins the host happens to have installed.
- a file holding an ``async def`` test is not run whole: plain pytest fails
  it while the per-test runner drives it, and ``--deselect`` matches by node
  id prefix, so deselecting ``test_a`` would also drop ``test_ab``. It is
  reported as skipped (``whole_file_skipped: async``).
- the child environment is the executor's (empty), and ``tmp_path`` lives
  inside the sandbox (``--basetemp``), so nothing outlives the run.
- the report kinds: ``failed`` (pytest ran and named failing tests) and
  ``not_run`` (a timeout, a startup failure, nothing collected, or an exit 0
  with no passed test). Both refuse, under different sentences.

Emits JSON: {whole_file_ran, whole_file_pass, whole_file_kind,
whole_file_report}; when it did not run: {whole_file_ran: false} plus
``whole_file_skipped: "async"`` for a suite with an async test.
"""

# /// llm-orc
# files = [
#   "_helpers.py",
#   "accept_executor.py",
#   "accept_executor_runner.py",
# ]
# ///

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from _helpers import deps as _deps
from _helpers import payload as _payload
from _helpers import response as _response
from accept_executor import _CHILD_ENV, _aggregate_budget, _materialize

REFUSAL = "the tests pass one at a time and fail when the file runs as a whole"
NOT_RUN_REFUSAL = "the tests file could not be run as a whole"
_TEST_FILE = "test_generated_whole_file.py"
PASSED = "passed"
FAILED = "failed"
NOT_RUN = "not_run"
SKIPPED = "skipped"
# the sandbox's own configuration, named so no workspace file can be it
_CONFIG_FILE = "llm_orc_whole_file_pytest.ini"
# where ``tmp_path`` directories go: inside the sandbox, so none outlives the run
_BASETEMP = "llm_orc_whole_file_tmp"
# the module ``-m`` runs; overridable so a test can show the fail-closed path
_PYTEST_MODULE = "pytest"
_ENV = {**_CHILD_ENV, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
_NAME_CAP = 5
_REPORT_CAP = 280
_PASSED_RE = re.compile(r"(?:^|, )[1-9]\d* passed\b")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FAILED_RE = re.compile(r"^(?:FAILED|ERROR) (\S+?)(?: - .*)?$")
# the final line: ``<n> <label>[, <n> <label>]... in <t>s``, a label being one
# or more words (``3 subtests passed``)
_SEGMENT = r"\d+ [a-z]+(?: [a-z]+)*"
_SUMMARY_RE = re.compile(rf"^({_SEGMENT}(?:, {_SEGMENT})*) in [0-9.]+s")
_COUNT_RE = re.compile(r"^(\d+) ([a-z ]+)$")
# the labels kept in a report; any other segment is dropped, never echoed
_KNOWN_LABELS = frozenset(
    {
        "passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed",
        "deselected", "warning", "warnings", "subtests passed",
        "subtests failed", "subtests skipped",
    }
)  # fmt: skip


def _parsed(deps: dict[str, object], name: str) -> dict[str, object]:
    try:
        parsed = json.loads(_response(deps.get(name, {})))
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def has_async_test(tests: str) -> bool:
    """A file holding an ``async def test_*`` is not run whole. Deselecting
    them by node id would also drop every test whose id they prefix."""
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.AsyncFunctionDef) and node.name.startswith("test_")
        for node in ast.walk(tree)
    )


def _known_counts(summary: str) -> str:
    """The segments of a summary line whose label is a known one."""
    kept = []
    for segment in summary.split(", "):
        counted = _COUNT_RE.match(segment)
        if counted and counted.group(2) in _KNOWN_LABELS:
            kept.append(segment)
    return ", ".join(kept)


def _report(output: str, passed: bool) -> str:
    """The failing test names and the pytest summary line, from ``-q -rfE``
    output. Only identifiers and digits survive, so no sandbox path can."""
    names: list[str] = []
    summary = ""
    for line in output.splitlines():
        failed = _FAILED_RE.match(line.strip())
        if failed:
            name = failed.group(1).rsplit("::", 1)[-1]
            names.append(name if _NAME_RE.fullmatch(name) else "(a test)")
            continue
        found = _SUMMARY_RE.match(line.strip().strip("=").strip())
        if found:
            summary = _known_counts(found.group(1))
    listed = ", ".join(dict.fromkeys(names[:_NAME_CAP]))
    more = len(names) - _NAME_CAP
    if more > 0:
        listed += f", and {more} more"
    parts = [part for part in (summary, listed) if part]
    if not parts:
        return "passed" if passed else ""
    return ": ".join(parts)[:_REPORT_CAP]


def run_whole_file_kind(
    tests: str,
    workspace: dict[str, str],
    *,
    base_dir: str | None = None,
) -> tuple[str, str]:
    """(kind, report) for ``tests`` run as one file by real pytest in a
    sandbox holding ``workspace``. ``kind`` is ``passed``; ``failed`` (pytest
    ran and named failing tests); or ``not_run`` (no verdict was produced:
    a timeout, a startup failure, nothing collected, no result)."""
    if has_async_test(tests):
        return SKIPPED, "async"
    timeout = _aggregate_budget()
    module = os.environ.get("LLM_ORC_WHOLE_FILE_PYTEST_MODULE", _PYTEST_MODULE)
    with tempfile.TemporaryDirectory(dir=base_dir) as tmp:
        _materialize(tmp, "", "", workspace, "")
        for runner_file in ("solution.py", "tests.py"):
            (Path(tmp) / runner_file).unlink(missing_ok=True)
        (Path(tmp) / _CONFIG_FILE).write_text("[pytest]\n", encoding="utf-8")
        (Path(tmp) / _TEST_FILE).write_text(tests, encoding="utf-8")
        argv = [
            sys.executable, "-B", "-m", module, "-q", "-rfE", "--tb=no",
            "-c", _CONFIG_FILE, "--rootdir", ".", f"--basetemp={_BASETEMP}",
            "-p", "no:cacheprovider", _TEST_FILE,
        ]  # fmt: skip
        try:
            done = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                check=False,
                env=_ENV,
            )
        except subprocess.TimeoutExpired:
            return NOT_RUN, f"the whole-file run timed out after {timeout:g}s"
    if done.returncode == 0:
        # a clean exit counts only with tests that passed: a conftest can end
        # the process with exit 0 before anything ran
        report = _report(done.stdout, True)
        if _PASSED_RE.search(report):
            return PASSED, report
        if report != "passed":
            # a summary with no passed test (every test skipped, say)
            return NOT_RUN, f"no test passed ({report})"
        return NOT_RUN, "the whole-file run could not finish (pytest gave no result)"
    if done.returncode == 1:
        # exit 1 is also what ``python -m <missing module>`` gives: a verdict
        # only when pytest printed a summary or named a failure
        report = _report(done.stdout, False)
        if report:
            return FAILED, report
        return NOT_RUN, "the whole-file run could not finish (pytest gave no result)"
    if done.returncode == 5:
        return NOT_RUN, "the whole-file run collected no tests"
    return NOT_RUN, f"the whole-file run could not finish (exit {done.returncode})"


def run_whole_file(
    tests: str,
    workspace: dict[str, str],
    *,
    base_dir: str | None = None,
) -> tuple[bool, str]:
    """(passed, report): ``run_whole_file_kind`` without the kind."""
    kind, report = run_whole_file_kind(tests, workspace, base_dir=base_dir)
    return kind == PASSED, report


def main() -> None:
    deps = _deps(_payload(sys.stdin.read().strip()))
    executor = _parsed(deps, "executor")
    tests = executor.get("tests")
    if executor.get("tests_pass") is not True or not isinstance(tests, str):
        print(json.dumps({"whole_file_ran": False}))
        return
    if not tests.strip():
        print(json.dumps({"whole_file_ran": False}))
        return
    raw = _parsed(deps, "prune").get("workspace")
    workspace = (
        {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    )
    kind, report = run_whole_file_kind(tests, workspace)
    if kind == SKIPPED:
        print(json.dumps({"whole_file_ran": False, "whole_file_skipped": report}))
        return
    print(
        json.dumps(
            {
                "whole_file_ran": True,
                "whole_file_pass": kind == PASSED,
                "whole_file_kind": kind,
                "whole_file_report": report,
            }
        )
    )


if __name__ == "__main__":
    main()
