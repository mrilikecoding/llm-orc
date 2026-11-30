#!/usr/bin/env python3
"""write-tests terminal — the ADR-024 envelope for a test deliverable (#98).

Ships the EXECUTOR-ECHOED tests (the exact artifact that ran against the
workspace) as the primary artifact, with the accept verdict in diagnostics.
On reject, composes a fresh-regeneration retry carry — the write-tests
shape has no held mode: tests are the moving side by definition, and the
executor's real-workspace failure report is the retry evidence.

A tests-only round may have dropped generated tests that failed against the
existing code (``tests_prune``); their names ride in diagnostics as
``tests_dropped``, only when there are some.
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import json
import sys

from _helpers import deps as _deps
from _helpers import embed_lines as _embed_lines
from _helpers import payload as _payload
from _helpers import response as _response


def _parsed(deps: dict[str, object], name: str) -> dict[str, object]:
    try:
        parsed = json.loads(_response(deps.get(name, {})))
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    deps = _deps(payload)
    executor = _parsed(deps, "executor")
    verdict = _parsed(deps, "accept_gate")
    dropped = _parsed(deps, "prune").get("dropped_tests")
    whole = _parsed(deps, "whole_file")
    tests = str(executor.get("tests", ""))
    summary = tests.splitlines()[0][:80] if tests.strip() else "test deliverable"

    diagnostics = {
        "ensemble": "write-tests",
        "accept": bool(verdict.get("accept", False)),
        "accept_reason": str(verdict.get("reason", "")),
        "tests_pass": bool(verdict.get("tests_pass", False)),
        "tests_adequate": bool(verdict.get("tests_adequate", False)),
    }
    if isinstance(dropped, list) and dropped:
        # the tests-only prune removed these before the real run; the
        # user's reply names them
        diagnostics["tests_dropped"] = [str(name) for name in dropped]
    if not diagnostics["accept"]:
        # embedded so no line starts at column 0, where a reader would take
        # it for a serve marker (#84 review B2)
        report = _embed_lines(str(executor.get("report", "")))
        reason = _embed_lines(str(diagnostics["accept_reason"]))
        if whole.get("whole_file_ran") and not whole.get("whole_file_pass"):
            # the executor's report says "all passed" here; the evidence is
            # the whole-file run
            report = _embed_lines(str(whole.get("whole_file_report", "")))
            if whole.get("whole_file_kind") == "failed":
                # the fix is independence between tests; a run that gave no
                # verdict says nothing about the tests, so it gets no advice
                report += (
                    " (the tests passed one at a time and failed together, so"
                    " the tests interfere with each other: make each test set"
                    " up its own data and never rely on state another test"
                    " left in the workspace code)"
                )
        diagnostics["retry_input"] = (
            f"{payload.get('input_data', '')}\n\n"
            f"[Previous round rejected: {reason}."
            f" Executor report against the workspace: {report}."
            f" Regenerate the tests to exercise the workspace code's real"
            f" behavior.]"
        )

    envelope = {
        "status": "success",
        "primary": tests,
        "structured": {"content": tests},
        "artifacts": [
            {
                "content_type": "text/x-python",
                "content": tests,
                "summary": summary,
            }
        ],
        "diagnostics": diagnostics,
    }
    print(json.dumps(envelope))


if __name__ == "__main__":
    main()
