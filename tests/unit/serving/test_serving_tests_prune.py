"""A tests-only round drops the generated tests that fail against the
existing code, and ships the survivors if they still pass and are adequate.

Recorded 2026-11-28/29: 10 of 63 tests-only turns were refused for "tests
did not pass"; in all 10 the round-1 survivors passed together and were
adequate, and the dropped tests were invented validation (``percent(-10, 5)``
expected to raise), exact float equality, or a wrong exception type. One
refused round had 0 of 12 passing (``NameError`` in every test) and must
still refuse.

These pins drive the deterministic chain with every node real: gather
contract -> probe -> prune -> executor -> judge -> accept_gate -> envelope,
and assert on the OUTCOME in the envelope. Nothing here reads a recorded run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"

CALC = (
    "def divide(a, b):\n"
    "    if b == 0:\n"
    '        raise ValueError("cannot divide by zero")\n'
    "    return a / b\n"
    "\n\n"
    "def percent(part, whole):\n"
    "    return divide(part, whole) * 100\n"
)
ASK = "write tests for existing calc.py"

DIVIDE_OK = (
    "def test_divide_returns_correct_result():\n    assert divide(10, 2) == 5.0\n"
)
DIVIDE_ZERO = (
    "def test_divide_by_zero_raises():\n"
    "    try:\n"
    "        divide(10, 0)\n"
    '        assert False, "expected ValueError"\n'
    "    except ValueError:\n"
    "        pass\n"
)
PERCENT_OK = (
    "def test_percent_returns_correct_result():\n    assert percent(25, 100) == 25.0\n"
)
# invented validation: percent() never raises on a negative
INVENTED_NEGATIVE = (
    "def test_percent_negative_raises():\n"
    "    try:\n"
    "        percent(-10, 5)\n"
    '        assert False, "expected ValueError"\n'
    "    except ValueError:\n"
    "        pass\n"
)
# invented validation: divide() never raises on a negative numerator
INVENTED_DIVIDE = (
    "def test_divide_negative_raises():\n"
    "    try:\n"
    "        divide(-1, 2)\n"
    '        assert False, "expected ValueError"\n'
    "    except ValueError:\n"
    "        pass\n"
)


def _node(script: str, deps: dict[str, Any], input_data: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"dependencies": deps}
    if input_data:
        payload["input_data"] = input_data
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _dep(value: Any) -> dict[str, str]:
    return {"response": value if isinstance(value, str) else json.dumps(value)}


def _sub_ensemble(terminal_text: str) -> str:
    return json.dumps(
        {
            "ensemble": "test-writer",
            "status": "completed",
            "results": {"out": {"response": terminal_text, "status": "success"}},
        }
    )


def _context() -> str:
    indented = "\n".join(f"  {line}" if line else "" for line in CALC.splitlines())
    return f"assistant: [read calc.py]\n{indented}\n\n\nCurrent request: {ASK}"


def _chain(tests: str) -> dict[str, Any]:
    """The write-tests-round tail with every node real."""
    gather = _node(
        "tests_gather.py",
        {"test_writer": _dep(_sub_ensemble(tests))},
        input_data=_context(),
    )
    probe = _node("accept_executor.py", {"gather": _dep(gather)})
    prune = _node("tests_prune.py", {"gather": _dep(gather), "probe": _dep(probe)})
    executor = _node("accept_executor.py", {"prune": _dep(prune)})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    accept_gate = _node(
        "accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)}
    )
    envelope = _node(
        "tests_envelope.py",
        {
            "prune": _dep(prune),
            "executor": _dep(executor),
            "accept_gate": _dep(accept_gate),
        },
        input_data=_context(),
    )
    return {
        "gather": gather,
        "prune": prune,
        "executor": executor,
        "envelope": envelope,
    }


def _suite(*tests: str) -> str:
    return "from calc import divide, percent\n\n" + "\n\n".join(tests)


def test_the_invented_validation_tests_are_dropped_and_the_survivors_ship() -> None:
    chain = _chain(
        _suite(DIVIDE_OK, INVENTED_DIVIDE, DIVIDE_ZERO, PERCENT_OK, INVENTED_NEGATIVE)
    )
    diag = chain["envelope"]["diagnostics"]
    primary = chain["envelope"]["primary"]

    assert diag["accept"] is True, diag
    assert diag["tests_dropped"] == [
        "test_divide_negative_raises",
        "test_percent_negative_raises",
    ]
    assert "test_divide_negative_raises" not in primary
    assert "test_percent_negative_raises" not in primary
    for kept in (
        "test_divide_returns_correct_result",
        "test_divide_by_zero_raises",
        "test_percent_returns_correct_result",
    ):
        assert kept in primary


def test_a_suite_where_nothing_passes_is_still_refused() -> None:
    chain = _chain(
        "\n\n".join(
            f"def test_{name}():\n    assert metrics.{name}() == 1\n"
            for name in ("alpha", "beta", "gamma")
        )
    )
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False
    assert "tests_dropped" not in diag
    assert "retry_input" in diag


def test_inadequate_survivors_are_still_refused() -> None:
    survivor = "def test_divide_exists():\n    assert callable(divide)\n"
    chain = _chain(_suite(survivor, INVENTED_NEGATIVE))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False, diag
    assert diag["tests_adequate"] is False


def test_a_failing_test_case_method_is_not_dropped() -> None:
    case = (
        "import unittest\n\n"
        "class DivideCase(unittest.TestCase):\n"
        "    def test_wrong(self):\n"
        "        self.assertEqual(divide(10, 2), 4.0)\n"
    )
    chain = _chain(_suite(DIVIDE_OK, PERCENT_OK, case))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False
    assert "tests_dropped" not in diag


def test_a_failing_function_beside_a_failing_class_case_is_not_dropped() -> None:
    case = (
        "import unittest\n\n"
        "class DivideCase(unittest.TestCase):\n"
        "    def test_wrong(self):\n"
        "        self.assertEqual(divide(10, 2), 4.0)\n"
    )
    chain = _chain(_suite(DIVIDE_OK, PERCENT_OK, INVENTED_NEGATIVE, case))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False
    assert "tests_dropped" not in diag


def test_a_suite_the_executor_could_not_fully_run_is_not_pruned() -> None:
    """Past the isolation cap the executor never ran some tests, so its list
    of failed names is not the whole story and nothing is dropped."""
    padding = [
        f"def test_adds_{i}():\n    assert divide({i + 2}, 1) == {i + 2}.0\n"
        for i in range(21)
    ]
    chain = _chain(_suite(INVENTED_NEGATIVE, *padding))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False
    assert "tests_dropped" not in diag


def test_a_failure_for_an_unprovided_fixture_is_not_dropped() -> None:
    needs_fixture = "def test_needs_a_fixture(capsys):\n    assert divide(4, 2) == 2\n"
    chain = _chain(_suite(DIVIDE_OK, PERCENT_OK, needs_fixture))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False
    assert "tests_dropped" not in diag


def test_an_all_passing_suite_ships_unchanged_and_reports_nothing_dropped() -> None:
    chain = _chain(_suite(DIVIDE_OK, DIVIDE_ZERO, PERCENT_OK))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is True
    assert "tests_dropped" not in diag
    assert chain["prune"]["tests"] == chain["gather"]["tests"]
    assert chain["envelope"]["primary"] == chain["prune"]["tests"]


# the executor rewrites this shape into ``with pytest.raises(...)`` and
# injects the pytest import
INVERTED = (
    "def test_divide_zero_expected():\n"
    "    try:\n"
    "        divide(10, 0)\n"
    "    except ValueError:\n"
    '        assert False, "Expected ValueError"\n'
)


def _single_pass(tests: str) -> dict[str, Any]:
    gather = _node(
        "tests_gather.py",
        {"test_writer": _dep(_sub_ensemble(tests))},
        input_data=_context(),
    )
    return _node("accept_executor.py", {"gather": _dep(gather)})


def test_repairing_twice_ships_what_one_repair_pass_gives_the_survivors() -> None:
    """The real run repairs tests the probe already repaired. The shipped
    file must equal one repair pass over the surviving tests."""
    pruned = _chain(_suite(DIVIDE_OK, INVERTED, PERCENT_OK, INVENTED_NEGATIVE))
    once = _single_pass(_suite(DIVIDE_OK, INVERTED, PERCENT_OK))

    assert pruned["prune"]["dropped_tests"] == ["test_percent_negative_raises"]
    assert pruned["executor"]["tests_raises_rewritten"] == 0
    assert "pytest.raises(ValueError)" in once["tests"]
    assert once["tests_raises_rewritten"] == 1
    assert pruned["envelope"]["primary"] == once["tests"]
    assert pruned["envelope"]["diagnostics"]["accept"] is True


def test_a_comment_directly_above_a_dropped_test_goes_with_it() -> None:
    """A comment that described a test that is gone must not stay behind. A
    comment parted from the def by a blank line, and the others, stay."""
    suite = (
        "from calc import divide, percent\n\n"
        "# keeps: divide\n" + DIVIDE_OK + "\n# keeps: parted by a blank line\n\n"
        "# goes: invented\n" + INVENTED_NEGATIVE + "\n# keeps: percent\n" + PERCENT_OK
    )
    chain = _chain(suite)
    primary = chain["envelope"]["primary"]

    assert chain["envelope"]["diagnostics"]["accept"] is True
    assert "test_percent_negative_raises" not in primary
    assert "# goes: invented" not in primary
    for kept in ("# keeps: divide", "# keeps: parted", "# keeps: percent"):
        assert kept in primary
    assert primary.count("\n\n\n") == 0


def test_a_test_called_from_outside_its_own_def_is_not_dropped() -> None:
    """A dropped test still named by a ``__main__`` guard would raise
    NameError under ``python file.py``; the sandbox never runs the guard, so
    the gate cannot see it. Such a suite refuses as before."""
    guard = (
        'if __name__ == "__main__":\n'
        "    test_divide_returns_correct_result()\n"
        "    test_percent_negative_raises()\n"
    )
    chain = _chain(_suite(DIVIDE_OK, PERCENT_OK, INVENTED_NEGATIVE, guard))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is False
    assert "tests_dropped" not in diag


def test_a_dropped_test_that_names_itself_is_still_dropped() -> None:
    recursive = (
        INVENTED_NEGATIVE + "    if False:\n        test_percent_negative_raises()\n"
    )
    chain = _chain(_suite(DIVIDE_OK, PERCENT_OK, recursive))
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is True, diag
    assert diag["tests_dropped"] == ["test_percent_negative_raises"]
