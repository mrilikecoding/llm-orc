#!/usr/bin/env python3
"""build-round node: say when an accepted edit breaks a test the workspace has.

The round's own tests are written for the change, so they say nothing about
the tests the user already has. Recorded 2026-12-03: a rename of
``TodoStore.complete`` passed its own tests and shipped while the target's
test file, in the workspace, still called ``complete``.

This node never changes a verdict and never causes a retry. It runs only on a
round the accept gate accepted. When the target's own test file
(``accepted_test_places``) is in the conversation, it runs that file under
real pytest in a sandbox: first on the candidate, and only when something
fails there, again on the file as it was. The envelope carries the answer on
the accepted deliverable and the reply says it in one sentence ahead of the
write (``emit.py``).

- ``regressed``: a test that failed on the candidate and did not fail on the
  file as it was. A test that already failed is not counted.
- ``unchecked``: the check could see nothing, so the reply says so: a test
  file whose latest read was cut, a run with no verdict (timeout, crash,
  pytest missing), or a file in which every test fails or errors on the file
  as it was (a fixture or layout the sandbox lacks; a file that does not
  load).
- ``passed``, ``none`` and ``skipped``: nothing to say. ``none`` is no test
  file in view (none listed, a cut listing, two candidates, a failed read).

Both runs use the sandbox's own empty pytest configuration and no plugins, as
``whole_file_run`` does. Each run is bounded by the executor's aggregate
budget (45 s), so the node waits at most 90 s and then reports ``unchecked``.
It runs for a fix-led edit as well, when its test file is in view. It never
runs for an existing-tests round (those tests are the spec) or an edit of a
file the gate does not know whole (``prior_status`` not ``known``).

Emits JSON: {existing_ran, existing_kind, existing_files, existing_failed}.
The lists hold only strict-alphabet tokens (ASCII paths and identifier names,
capped in length; anything else is a placeholder), so no text of the code
under test reaches the wire.
"""

# /// llm-orc
# files = [
#   "_helpers.py",
#   "accept_executor.py",
#   "accept_executor_runner.py",
#   "accept_gather.py",
# ]
# ///

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from _helpers import _FILE_HEADER_RE, accepted_test_places, column_lines
from _helpers import deps as _deps
from _helpers import payload as _payload
from _helpers import response as _response
from accept_executor import _CHILD_ENV, _aggregate_budget, _materialize
from accept_gather import _placed, _sandbox_root

_CONFIG_FILE = "llm_orc_existing_tests_pytest.ini"
_BASETEMP = "llm_orc_existing_tests_tmp"
# the module ``-m`` runs; overridable so a test can show the fail-closed path
_PYTEST_MODULE = "pytest"
_ENV = {**_CHILD_ENV, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
_NAMES_CAP = 200
_PATH_MAX = 100
_NAME_MAX = 60
_RESULT_RE = re.compile(r"^(PASSED|FAILED|ERROR) (\S+)")
_PATH_RE = re.compile(r"[A-Za-z0-9_./-]+")
_PATH_PLACEHOLDER = "(a test file)"
_NAME_PLACEHOLDER = "(a test)"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# a latest rendering that is not a whole file; a failed read is not here: the
# file was not there to read, and nothing is known of it
_CUT_VARIANTS = frozenset({" (truncated)", " (oversize)", " (over-budget)"})
_NO_TESTS_EXIT = 5
_UNCHECKED = "unchecked"


def _parsed(deps: dict[str, object], name: str) -> dict[str, object]:
    try:
        parsed = json.loads(_response(deps.get(name, {})))
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _result(kind: str, files: list[str], failed: list[str]) -> dict[str, object]:
    return {
        "existing_ran": kind not in ("skipped", "none"),
        "existing_kind": kind,
        "existing_files": files,
        "existing_failed": failed,
    }


def _cut_files(context: str, target_path: str) -> list[str]:
    """The target's own test files whose latest rendering in the context was
    cut, placed the way the sandbox places them."""
    root = _sandbox_root(context, target_path)
    places = accepted_test_places(target_path)
    latest: dict[str, str] = {}
    for line in column_lines(context):
        header = _FILE_HEADER_RE.match(line)
        if header:
            latest[_placed(header.group(1), root)] = header.group(2) or ""
    return sorted(p for p in places if latest.get(p, "") in _CUT_VARIANTS)


def _pytest(
    workspace: dict[str, str], files: list[str]
) -> tuple[set[str], set[str]] | None:
    """(passed ids, failed ids) of ``files`` run as one pytest session in a
    sandbox holding ``workspace``, or None when the run gave no verdict."""
    timeout = _aggregate_budget()
    module = os.environ.get("LLM_ORC_EXISTING_TESTS_PYTEST_MODULE", _PYTEST_MODULE)
    with tempfile.TemporaryDirectory() as tmp:
        _materialize(tmp, "", "", workspace, "")
        for runner_file in ("solution.py", "tests.py"):
            (Path(tmp) / runner_file).unlink(missing_ok=True)
        (Path(tmp) / _CONFIG_FILE).write_text("[pytest]\n", encoding="utf-8")
        argv = [
            sys.executable, "-B", "-m", module, "-q", "-rA", "--tb=no",
            "-c", _CONFIG_FILE, "--rootdir", ".", f"--basetemp={_BASETEMP}",
            "-p", "no:cacheprovider", *files,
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
            return None
    passed: set[str] = set()
    failed: set[str] = set()
    for line in done.stdout.splitlines():
        found = _RESULT_RE.match(line)
        if found:
            (passed if found.group(1) == "PASSED" else failed).add(found.group(2))
    if done.returncode in (0, _NO_TESTS_EXIT) and not failed:
        return passed, failed
    if done.returncode in (1, 2) and failed:
        return passed, failed
    return None


def _safe_path(path: str) -> str:
    """``path`` when it is a plain ASCII workspace path of bounded length."""
    if len(path) <= _PATH_MAX and _PATH_RE.fullmatch(path):
        return path
    return _PATH_PLACEHOLDER


def _safe_name(name: str) -> str:
    bare = name.split("[", 1)[0]
    if len(bare) <= _NAME_MAX and _NAME_RE.fullmatch(bare):
        return bare
    return _NAME_PLACEHOLDER


def _token(node_id: str, files: list[str]) -> str:
    """A failing test's id as the wire may carry it: a path the gate ran,
    sanitized the way the file list is, then identifier-only names (a
    parametrize suffix is dropped, anything else becomes a placeholder)."""
    path, *names = node_id.split("::")
    shown = [_safe_path(path) if path in files else _PATH_PLACEHOLDER]
    shown.extend(_safe_name(name) for name in names)
    return "::".join(shown)


def _safe_files(files: list[str]) -> list[str]:
    return [_safe_path(f) for f in files]


def check(
    gather: dict[str, object],
    executor: dict[str, object],
    gate: dict[str, object],
    context: str,
) -> dict[str, object]:
    """The node's answer for one round."""
    target_path = str(gather.get("target_path", ""))
    base = target_path.rsplit("/", 1)[-1]
    code = executor.get("code")
    if (
        gather.get("prior_status") != "known"
        or gather.get("existing_tests")
        or not base.endswith(".py")
        or base.startswith("test_")
        or gate.get("accept") is not True
        or not isinstance(code, str)
        or not code.strip()
    ):
        return _result("skipped", [], [])
    cut = _cut_files(context, target_path)
    if cut:
        return _result(_UNCHECKED, _safe_files(cut), [])
    raw = gather.get("workspace")
    workspace = (
        {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    )
    files = sorted(p for p in accepted_test_places(target_path) if p in workspace)
    if not files:
        return _result("none", [], [])
    shown = _safe_files(files)
    after = _pytest({**workspace, target_path: code}, files)
    if after is None:
        return _result(_UNCHECKED, shown, [])
    if not after[1]:
        return _result("passed", shown, [])
    before = _pytest(workspace, files)
    if before is None or not before[0]:
        # no verdict, or nothing passed before: the check can see nothing
        return _result(_UNCHECKED, shown, [])
    broken = sorted(after[1] - before[1])
    if not broken:
        return _result("passed", shown, [])
    names: list[str] = []
    for node in broken:
        token = _token(node, files)
        # two tests that both render as a placeholder are two tests
        if token not in names or "(a test" in token:
            names.append(token)
    return _result("regressed", shown, names[:_NAMES_CAP])


def main() -> None:
    raw = sys.stdin.read().strip()
    try:
        payload = _payload(raw)
        deps = _deps(payload)
        answer = check(
            _parsed(deps, "gather"),
            _parsed(deps, "executor"),
            _parsed(deps, "accept_gate"),
            str(payload.get("input_data", "")),
        )
    except Exception:  # noqa: BLE001 - a crash must not read as "no tests"
        answer = _result(_UNCHECKED, [_PATH_PLACEHOLDER], [])
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
