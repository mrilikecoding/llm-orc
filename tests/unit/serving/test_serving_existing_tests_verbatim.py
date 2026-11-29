"""An existing-tests round runs the user's test file exactly as written (#182).

The executor's pre-run repairs (bare-assert removal, unbound-callable
excision, inverted-expectation rewrite, removal guards, import injection)
exist for MODEL-written tests. Applied to a user's file they can drop or
invert the test that is the spec, so a wrong candidate passes. Each premise
is checked with real pytest on the user's file.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
EXECUTOR = SCRIPTS / "accept_executor.py"
GATHER = SCRIPTS / "accept_gather.py"

HELPERS = "def make_empty():\n    return []\n"
SCALE = "def scale(values, factor):\n    return [v * factor for v in values]\n"

STAR_IMPORT_TESTS = (
    "import pytest\n\n"
    "from helpers import *\n"
    "from buggy import scale\n\n\n"
    "def test_scale_basic():\n"
    "    assert scale([1, 2], 2) == [2, 4]\n\n\n"
    "def test_scale_empty_raises():\n"
    "    with pytest.raises(ValueError):\n"
    "        scale(make_empty(), 2)\n"
)
UNDEFINED_NAME_TESTS = (
    "import pytest\n\n"
    "from buggy import scale\n\n\n"
    "def test_scale_basic():\n"
    "    assert scale([1, 2], 2) == [2, 4]\n\n\n"
    "def test_scale_empty_raises():\n"
    "    with pytest.raises(ValueError):\n"
    "        scale(empty_values(), 2)\n"
)
GUARD_TARGET = "GUARD = False\n\n\n" + SCALE
BARE_ASSERT_TESTS = (
    "from buggy import *\n\n\n"
    "def test_basic():\n"
    "    assert scale([1, 2], 2) == [2, 4]\n\n\n"
    "def test_guard_is_on():\n"
    "    scale([1], 2)\n"
    "    assert GUARD\n"
)
RAISING_TARGET = (
    "def scale(values, factor):\n"
    "    if not values:\n"
    '        raise ValueError("no values")\n'
    "    return [v * factor for v in values]\n"
)
MUST_NOT_RAISE_TESTS = (
    "from buggy import scale\n\n\n"
    "def test_scale_basic():\n"
    "    assert scale([1, 2], 2) == [2, 4]\n\n\n"
    "def test_scale_empty_does_not_raise():\n"
    "    try:\n"
    "        scale([], 2)\n"
    "    except ValueError:\n"
    '        assert False, "Expected scale([]) to return [] '
    'but ValueError was raised"\n'
)

REMOVAL_TESTS = (
    "import os\n\nfrom buggy import scale\n\n\n"
    "def test_x():\n"
    '    os.remove("nothing.txt")\n'
    "    assert scale([1], 2) == [2]\n"
)
UNIMPORTED_TESTS = (
    "from buggy import scale\n\n\n"
    "def test_x():\n"
    "    assert os.path.sep and scale([1], 2) == [2]\n"
)

# (id, user's tests, target as the workspace has it, extra workspace files)
CASES: list[tuple[str, str, str, dict[str, str]]] = [
    ("star-import", STAR_IMPORT_TESTS, SCALE, {"helpers.py": HELPERS}),
    ("undefined-name", UNDEFINED_NAME_TESTS, SCALE, {}),
    ("bare-assert", BARE_ASSERT_TESTS, GUARD_TARGET, {}),
    ("must-not-raise", MUST_NOT_RAISE_TESTS, RAISING_TARGET, {}),
    ("removal", REMOVAL_TESTS, SCALE, {}),
    ("unimported", UNIMPORTED_TESTS, SCALE, {}),
]


def real_pytest_passes(
    tmp_path: Path, tests: str, candidate: str, extra: dict[str, str]
) -> bool:
    """Real pytest on the user's file against the candidate."""
    (tmp_path / "test_buggy.py").write_text(tests)
    (tmp_path / "buggy.py").write_text(candidate)
    for name, body in extra.items():
        (tmp_path / name).write_text(body)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0


def run_executor(payload: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(EXECUTOR)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _payload(
    tests: str, code: str, target: str, extra: dict[str, str], **more: Any
) -> dict[str, Any]:
    return {
        "requirement": "fix the bug in buggy.py",
        "code": code,
        "tests": tests,
        "workspace": {"buggy.py": target, "test_buggy.py": tests, **extra},
        "target_file": "buggy.py",
        "target_path": "buggy.py",
        **more,
    }


@pytest.mark.parametrize(
    ("tests", "target", "extra"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_the_user_file_runs_as_written_and_a_wrong_candidate_fails(
    tmp_path: Path, tests: str, target: str, extra: dict[str, str]
) -> None:
    assert not real_pytest_passes(tmp_path, tests, target, extra)

    out = run_executor(_payload(tests, target, target, extra, existing_tests=True))

    assert out["tests"] == tests
    assert out["tests_pass"] is False
    assert out["tests_sanitized"] == 0
    assert out["tests_excised"] == 0
    assert out["tests_raises_rewritten"] == 0
    assert out["tests_removals_guarded"] == 0
    assert out["tests_imports_injected"] == 0


def test_a_right_candidate_passes_the_user_file_as_written(tmp_path: Path) -> None:
    fixed = SCALE.replace(
        "    return", '    if not values:\n        raise ValueError("no")\n    return'
    )
    extra = {"helpers.py": HELPERS}
    assert real_pytest_passes(tmp_path, STAR_IMPORT_TESTS, fixed, extra)

    out = run_executor(
        _payload(STAR_IMPORT_TESTS, fixed, SCALE, extra, existing_tests=True)
    )

    assert out["tests_pass"] is True
    assert out["tests"] == STAR_IMPORT_TESTS


def test_other_rounds_still_repair_model_written_tests() -> None:
    # same payload without the flag: the repairs apply, exactly as before
    out = run_executor(_payload(BARE_ASSERT_TESTS, GUARD_TARGET, GUARD_TARGET, {}))

    assert out["tests_sanitized"] == 1
    assert "GUARD" not in out["tests"]


def test_gather_echoes_an_existing_tests_file_without_injected_imports() -> None:
    marker = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"
    note = "[The workspace's own tests fail on the current code: x."
    tests = "def test_x():\n    assert scale([1], 2) == [2]\n"
    context = "assistant: [read buggy.py]\n" + "".join(
        f"  {line}\n" for line in SCALE.splitlines()
    )
    text = (
        f"{context}\n\nCurrent request: fix the bug in buggy.py\n\n{note}"
        f" The tests below are the spec.]\n\n{marker}\n```python\n"
        + "\n".join(f"  {line}" for line in tests.split("\n"))
        + "\n```"
    )
    payload = {"input_data": text, "dependencies": {"code_writer": {"response": ""}}}
    out = subprocess.run(
        [sys.executable, str(GATHER)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert json.loads(out)["tests"] == tests


@pytest.mark.parametrize(
    ("tests", "target", "counter"),
    [
        (UNDEFINED_NAME_TESTS, SCALE, "tests_excised"),
        (MUST_NOT_RAISE_TESTS, RAISING_TARGET, "tests_raises_rewritten"),
    ],
    ids=["excision", "rewrite"],
)
def test_without_the_flag_every_repair_still_fires(
    tests: str, target: str, counter: str
) -> None:
    out = run_executor(_payload(tests, target, target, {}))

    assert out[counter] == 1
    assert out["tests"] != tests


def test_the_executor_runs_every_test_def_of_a_held_file() -> None:
    tests = (
        "import pytest\n\nfrom buggy import scale\n\n\n"
        "def helper():\n    return 1\n\n\n"
        "def test_a():\n    assert scale([1], 2) == [2]\n\n\n"
        "def test_b(tmp_path):\n    assert tmp_path.exists()\n\n\n"
        "def test_c():\n    with pytest.raises(ValueError):\n"
        '        raise ValueError("x")\n'
    )

    out = run_executor(_payload(tests, SCALE, SCALE, {}, existing_tests=True))

    assert out["n_tests"] == 3
    assert out["tests_pass"] is True


def test_known_divergence_state_shared_between_tests_passes_the_gate_not_pytest(
    tmp_path: Path,
) -> None:
    # KNOWN DIVERGENCE, pinned so a change is deliberate. The gate runs each
    # test in its own process; pytest runs them in one interpreter, so a test
    # that changes state another test reads passes here and fails there. The
    # delegated pytest run after the write is the judge (design note).
    target = "REGISTRY = []\n\n\n" + SCALE
    fixed = target.replace(
        "    return", '    if not values:\n        raise ValueError("no")\n    return'
    )
    tests = (
        "import pytest\n\nimport buggy\n\n\n"
        "def test_registers():\n    buggy.REGISTRY.append(1)\n\n\n"
        "def test_registry_is_empty():\n    assert buggy.REGISTRY == []\n\n\n"
        "def test_scale_empty_raises():\n"
        "    with pytest.raises(ValueError):\n"
        "        buggy.scale([], 2)\n"
    )
    assert not real_pytest_passes(tmp_path, tests, fixed, {})

    out = run_executor(_payload(tests, fixed, target, {}, existing_tests=True))

    assert out["tests_pass"] is True
