"""The run-command shape's reading of an ask.

The rules are few. A pytest ask runs exactly what main's classify ran for it
(`pytest -q` plus the test files main names); every ruff ask runs
`ruff check .` and no path is read from it. Two ruff asks are refused by name
("ruff format" and both `ruff` and `pytest`). Every ask goes through the real
``classify.py`` (is it a run) and the real ``command_select.py`` (which command,
or why none). Main's copy comes from ``git archive`` of the commit the branch
was cut from.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from llm_orc.core.execution.effect_commands import render

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
MAIN_COMMIT = "47372272"


def _run(script: Path, envelope: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(envelope),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _select(task: str) -> dict[str, Any]:
    return _run(SCRIPTS / "command_select.py", {"input_data": task})


def _classify(script: Path, task: str) -> dict[str, Any]:
    return _run(script, {"input": json.dumps({"task": task})})


def _line(selected: dict[str, Any]) -> str:
    return render(selected["command"], selected["args"])


@pytest.fixture(scope="module")
def main_classify(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Main's classify.py, extracted from git; skips when absent."""
    target = tmp_path_factory.mktemp("main_scripts")
    archive = subprocess.run(
        ["git", "archive", MAIN_COMMIT, ".llm-orc/scripts/agentic_serving"],
        cwd=REPO,
        capture_output=True,
    )
    if archive.returncode != 0:
        pytest.skip(f"commit {MAIN_COMMIT} is not available")
    subprocess.run(["tar", "-x", "-C", str(target)], input=archive.stdout, check=True)
    return target / ".llm-orc" / "scripts" / "agentic_serving" / "classify.py"


# Asks of every shape: some main runs, some it does not. No ask here has the
# word ruff (the ruff rows are below).
_CORPUS = [
    # ordinary phrasings
    "run the tests",
    "run the test suite",
    "run pytest",
    "rerun the tests",
    "re-run the tests",
    "execute the tests",
    "execute the test suite please",
    "can you run the tests",
    "could you run the tests for me?",
    "please run the tests",
    "run all tests and tell me what fails",
    "run the tests again please",
    "run the tests and report",
    "run the tests and tell me if anything is -1",
    "Run the tests.",
    "RUN THE TESTS",
    "run the unit tests",
    "run every single one of the unit tests",
    "run the tests quietly",
    "run the tests, then summarise",
    "okay, run the tests now",
    "now run pytest and show me the result",
    "should I run the tests?",
    "don't run the tests",
    "what do the tests say? run them",
    "tests please, run them",
    "I want you to run the tests",
    "run the whole suite",
    "run my tests",
    "run tests",
    # file names as context
    "run the tests, I think calc.py is broken",
    "run the tests, todo.py is failing",
    "I just changed calc.py, run the tests",
    "run the tests (I changed calc.py)",
    "run the tests and tell me if calc.py is the problem",
    "run the tests we wrote for calc.py",
    "run the tests on node.js",
    "run the tests, see output in results.json",
    "run the unit tests for calc.py",
    "run the tests, calc.py and todo.py changed",
    "run the tests after editing README.md",
    "run the tests, config.yaml has a new key",
    "run the tests in calc.py",
    "run pytest on calc.py",
    "the bug is in src/calc.py, run the tests",
    # named test files
    "run test_calc.py",
    "run test_calc.py and test_todo.py",
    "run test_calc.py, then test_todo.py",
    "run tests/test_calc.py",
    "run pytest tests/test_calc.py",
    "run pytest -q test_calc.py",
    "run the tests in test_calc.py please",
    "run the tests -- the ones in test_calc.py",
    "execute test_todo.py",
    "rerun test_calc.py",
    "run test_calc.py twice",
    "run test_calc.py test_calc.py",
    "run tests/unit/test_calc.py and tests/unit/test_todo.py",
    "run test_a.py, test_b.py, test_c.py",
    "run `test_calc.py`",
    'run "test_calc.py"',
    "run (test_calc.py)",
    "run test_calc.py.",
    "run test_my-file.py",
    "run test_calc.py::test_add",
    "run test_calc.py::TestCalc::test_add",
    "run the test test_calc.py::test_add",
    # directories
    "run tests/",
    "run pytest tests/",
    "run tests/unit/",
    "run the tests in tests/",
    "run the tests in the tests folder",
    "run the tests in src/",
    "run the tests, I changed src/",
    "run the tests in src/ and tests/",
    "run the tests in My Tests/",
    "run the tests in ../other/",
    "run the tests in /abs/path/",
    "run the tests in ~/proj/",
    "run the tests in ./tests",
    "run the tests in tests/unit please",
    "run the tests in the unit directory",
    "run the tests under tests/integration/ only",
    "run pytest tests/ test_x.py",
    "run the tests, the failing ones are in tests/",
    # dashes
    "run the tests -- see what breaks",
    "run the tests - see what breaks",
    "run the tests — see what breaks",
    "run the tests -- all of them",
    "run the tests -- quickly -- please",
    "run the tests --",
    "run the tests -",
    "run tests w/ coverage",
    "run the tests w/o the slow ones",
    "run the tests (and -- if it fails -- say why)",
    "run the tests, a -> b",
    "run the tests, 3-4 of them might fail",
    "run the tests, is it e-mail related?",
    # options
    "run pytest -q",
    "run pytest -v",
    "run pytest -x",
    "run the tests -q",
    "run the tests quietly (-q)",
    "run the tests with -x",
    "run pytest --cov",
    "run pytest -n 4",
    "run pytest --maxfail=2",
    "run pytest -k calc",
    "run pytest -v -x tests/",
    "run pytest --tb=short",
    "run the tests with the -vv flag",
    "run the tests, pass --lf",
    "run the tests -x -q",
    "run pytest -q -- test_calc.py",
    # urls and punctuation
    "run the tests, see https://example.com/docs/",
    "run the tests, see https://example.com/docs/index.html",
    "run the tests (https://ci.example.com/run/42/)",
    "run the tests, docs at http://localhost:8000/",
    "run the tests, it uses std::vector somewhere",
    "run the tests, Foo::bar is the suspect",
    "run the tests; I'll wait",
    "run the tests!",
    "run the tests?",
    "run the tests... please",
    "run the tests: all of them",
    "run the tests & tell me",
    "run the tests | tail",
    "run the tests > out.txt",
    "run the tests && git push",
    "run the tests; rm -rf /",
    "run the tests $(whoami)",
    "run the tests `ls`",
    "run the tests 'quietly'",
    'run the "unit" tests',
    "run the tests, it costs $5",
    "run the tests 100% please",
    "run the tests #1",
    "run the tests @ home",
    "run the tests, e.g. the slow ones",
    "run the tests i.e. all of them",
    "run the tests v1.2.3",
    "run the tests on python3.12",
    # non-ascii and typos
    "run the tests in café/",
    "run test_café.py",
    "run the tests ✓",
    "run the tests, über important",
    "run teh tests",
    "rn the tests",
    "run the tsts",
    "runn the tests",
    "run the test",
    "run pytset",
    "run the tests pls",
    "run the tests asap",
    # multi-line and composite
    "run the tests\nthen tell me what failed",
    "run the tests.\nThen update the README.md.",
    "run the tests and fix what fails",
    "write tests and run them",
    "fix add.py and rerun the tests",
    "create a test for add and run the tests",
    "update the docs and run the tests",
    "what does add.py do",
    "explain the tests",
    "how do I run the tests?",
    "tell me about the test suite",
    "add a function to calc.py",
    "hello",
    "run the build",
    "run the server",
    "run the migration, then the tests",
    "execute order 66",
    "run along now",
    "the tests ran fine yesterday",
    "I ran the tests, they failed",
    "running the tests takes forever",
    "test_calc.py is red",
    "did you run the tests?",
    "run it again",
    "run that",
    "run them",
]

# Asks naming a test file the registry refuses: main runs them, this serve
# refuses and names the file.
_EXPECTED_REFUSALS = {
    "run test_café.py": "test_café.py",
}


_Reading = tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]


def _readings(main_classify: Path, ask: str) -> _Reading:
    """Main's routing of ``ask``, this tree's, and this tree's selection
    when both run it. Each is one script run in its own process."""
    on_main = _classify(main_classify, ask)
    here = _classify(SCRIPTS / "classify.py", ask)
    both_run = on_main["target"] == "need-run" and here["target"] == "run-command"
    selected = _select(here["dispatch_input"]) if both_run else None
    return on_main, here, selected


def test_every_ask_main_runs_gets_main_command_and_no_other_ask_routes_to_a_run(
    main_classify: Path,
) -> None:
    assert len(_CORPUS) >= 150
    assert all("ruff" not in ask.lower() for ask in _CORPUS)
    # about 450 script runs: side by side they take seconds, in a row minutes
    with ThreadPoolExecutor(max_workers=8) as pool:
        readings = list(pool.map(lambda ask: _readings(main_classify, ask), _CORPUS))
    main_runs = matched = refused = 0
    for ask, (on_main, here, selected) in zip(_CORPUS, readings, strict=True):
        if on_main["target"] != "need-run":
            assert here["target"] != "run-command", ask
            continue
        main_runs += 1
        assert here["target"] == "run-command", ask
        assert selected is not None
        if ask in _EXPECTED_REFUSALS:
            assert selected["ok"] is False, ask
            assert _EXPECTED_REFUSALS[ask] in selected["reason"], ask
            refused += 1
            continue
        assert selected["ok"] is True, (ask, selected)
        assert _line(selected) == on_main["needs_run"], ask
        matched += 1
    assert main_runs >= 90
    assert matched + refused == main_runs
    print(f"parity: main runs {main_runs}, match {matched}, refused {refused}")


_RUFF_RUNS = [
    "run ruff",
    "run ruff check",
    "run ruff on the project",
    "run ruff on src/",
    "run ruff check src/",
    "run ruff check src",
    "run ruff check src/ and tests",
    "run ruff on calc.py",
    "run ruff on test_calc.py",
    "run ruff check .",
    "run ruff check ./src/",
    "run ruff check .github/",
    "run ruff check ../x.py",
    "run ruff check /abs/x.py",
    'run ruff check "x y.py"',
    "run ruff check `calc.py`",
    "run the ruff linter",
    "run ruff on src/ but not tests/",
    "run ruff on everything except tests/",
    "run ruff -- that is the linter",
    "run ruff (see https://docs.astral.sh/ruff/)",
    "run ruff check --select E",
    "run ruff -q",
    "run ruff check src::x",
    "run ruff, format it afterwards",
    "please run ruff",
    "Please, run ruff on the tests",
    "rerun ruff",
    "execute ruff check",
    "run ruff on std::vector.py",
    "run ruff on café/",
    "run ruff and tell me what it finds",
    "run the tests and ruff",
    "run ruff on the tests",
    "run ruff w/ the default rules",
]


@pytest.mark.parametrize("task", _RUFF_RUNS)
def test_a_ruff_run_is_ruff_check_on_the_whole_project(task: str) -> None:
    decision = _classify(SCRIPTS / "classify.py", task)
    assert decision["target"] == "run-command", task
    selected = _select(decision["dispatch_input"])
    assert selected["ok"] is True, selected
    assert selected["command"] == "ruff_check"
    assert _line(selected) == "ruff check ."


def test_the_pytest_half_of_run_the_tests_and_ruff_is_not_run() -> None:
    # ruff wins and only `ruff check .` runs; the reply says what ran
    assert _line(_select("run the tests and ruff")) == "ruff check ."


def test_ruff_check_fix_routes_as_on_main(main_classify: Path) -> None:
    # "fix" is a build verb in the routing, so this is no run on either side
    task = "run ruff check --fix"
    here = _classify(SCRIPTS / "classify.py", task)
    assert here["target"] == _classify(main_classify, task)["target"]
    assert here["target"] != "run-command"


@pytest.mark.parametrize(
    ("task", "named"),
    [
        ("run ruff format", "ruff format"),
        ("run ruff   format", "ruff   format"),
        ("Run Ruff Format please", "Ruff Format"),
        ("run ruff\tformat", "ruff\tformat"),
    ],
)
def test_ruff_format_is_refused_by_name(task: str, named: str) -> None:
    decision = _classify(SCRIPTS / "classify.py", task)
    assert decision["target"] == "run-command"
    selected = _select(decision["dispatch_input"])
    assert selected["ok"] is False
    assert f'"{named}"' in selected["reason"]
    assert "`ruff check` only" in selected["reason"]


def test_ruff_format_is_refused_when_select_reads_the_ask_alone() -> None:
    # "code" is a build verb, so classify sends "run ruff FORMAT the code" to
    # the build path (routing is unchanged); the selection still refuses it
    selected = _select("run ruff FORMAT the code")
    assert selected["ok"] is False
    assert '"ruff FORMAT"' in selected["reason"]


@pytest.mark.parametrize(
    "task",
    ["run ruff and pytest", "run pytest and ruff", "run ruff, then pytest"],
)
def test_ruff_and_pytest_in_one_ask_is_refused(task: str) -> None:
    decision = _classify(SCRIPTS / "classify.py", task)
    assert decision["target"] == "run-command"
    selected = _select(decision["dispatch_input"])
    assert selected["ok"] is False
    assert "one command at a time" in selected["reason"]


@pytest.mark.parametrize(
    "task", ["should I run ruff?", "don't run ruff", "can you run ruff?"]
)
def test_a_ruff_question_or_negation_is_not_a_run(task: str) -> None:
    assert _classify(SCRIPTS / "classify.py", task)["target"] != "run-command"


def test_an_ask_that_is_no_run_names_no_command() -> None:
    assert _select("what does add.py do") == {
        "ok": False,
        "reason": "the ask does not name a command to run",
    }
