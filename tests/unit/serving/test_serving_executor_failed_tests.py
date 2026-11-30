"""The executor names the tests that failed, as data (tests-only drop).

``tests_prune`` must know WHICH tests contradicted the existing code, and
must not read the human ``report`` text to find out. The field appears only
when there are names to report, so every other output stays unchanged.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
EXECUTOR = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_executor.py"

CODE = "def total(a, b):\n    return a + b\n"


def _executor(tests: str) -> dict[str, Any]:
    payload = {
        "requirement": "r",
        "code": "",
        "tests": tests,
        "workspace": {"calc.py": CODE},
    }
    out = subprocess.run(
        [sys.executable, str(EXECUTOR)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_failed_test_names_are_reported_as_data() -> None:
    result = _executor(
        "from calc import total\n"
        "def test_ok():\n    assert total(1, 2) == 3\n"
        "def test_bad():\n    assert total(1, 2) == 4\n"
    )
    assert result["tests_pass"] is False
    assert result["failed_tests"] == ["test_bad"]


def test_an_all_passing_run_reports_no_failed_tests_field() -> None:
    result = _executor(
        "from calc import total\ndef test_ok():\n    assert total(1, 2) == 3\n"
    )
    assert result["tests_pass"] is True
    assert "failed_tests" not in result
