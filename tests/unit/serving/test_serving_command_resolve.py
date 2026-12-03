"""The run-command shape's resolve node: a seat's proposed ruff targets.

The seat is a model node, so it is stubbed here: ``_through_shape`` runs the
real ``command_select.py``, calls the stub only when select says the ask wants
targets (the shape's ``when:`` guard), then runs the real
``command_resolve.py`` on what the stub said. Only a path the user typed as a
whole token of the ask, and that the registry's path rule accepts, survives;
anything else falls back to ``ruff check .``, the command every ruff ask ran
before the seat.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from llm_orc.core.execution.effect_commands import render
from tests.unit.serving.test_serving_command_select import _CORPUS, _RUFF_RUNS

SCRIPTS = Path(__file__).resolve().parents[3] / ".llm-orc" / "scripts"
SELECT = SCRIPTS / "agentic_serving" / "command_select.py"
RESOLVE = SCRIPTS / "agentic_serving" / "command_resolve.py"
sys.path.insert(0, str(SCRIPTS / "agentic_serving"))
# the same functions the scripts' main() call, so these rows and the scripts
# cannot diverge; the subprocess tests at the end pin the envelope and output
command_select = importlib.import_module("command_select")
command_resolve = importlib.import_module("command_resolve")

Seat = Callable[[str], dict[str, Any] | None]


def _script(script: Path, envelope: dict[str, Any]) -> dict[str, Any]:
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
    result: dict[str, Any] = command_select.select(task)
    return result


def _resolve(task: str, seat: dict[str, Any] | None) -> dict[str, Any]:
    """The resolve node over select's real output and ``seat``, the seat
    node's result as the engine hands it over (None: it did not run)."""
    deps: dict[str, Any] = {"select": {"response": json.dumps(_select(task))}}
    if seat is not None:
        deps["targets"] = seat
    result: dict[str, Any] = command_resolve.from_dependencies(deps)
    return result


def _says(text: str | None) -> dict[str, Any]:
    return {"status": "success", "response": text}


def _proposes(*paths: Any) -> dict[str, Any]:
    return _says(json.dumps({"paths": list(paths)}))


def _line(resolved: dict[str, Any]) -> str:
    assert resolved["ok"] is True, resolved
    return render(resolved["command"], resolved["args"])


def _through_shape(task: str, seat: Seat) -> tuple[dict[str, Any], int]:
    """(what resolve said, how many times the seat was asked)."""
    asked = 0
    proposal = None
    if _select(task).get("ask_targets"):
        asked += 1
        proposal = seat(task)
    return _resolve(task, proposal), asked


class TestSelectSaysWhetherTheSeatIsAsked:
    def test_a_ruff_ask_wants_targets_and_carries_the_ask(self) -> None:
        selected = _select("run ruff check src/app.py")
        assert selected["ok"] is True
        assert selected["ask_targets"] is True
        assert selected["ask"] == "run ruff check src/app.py"

    @pytest.mark.parametrize(
        "task",
        ["run the tests", "run test_calc.py", "run ruff format", "run ruff and pytest"],
    )
    def test_a_pytest_ask_and_a_refused_ask_want_none(self, task: str) -> None:
        assert _select(task)["ask_targets"] is False


class TestAWordWithAnotherMeaningAsksNoSeat:
    """The seat is not asked, so the whole project runs as it did before."""

    @pytest.mark.parametrize(
        "task",
        [
            "run the tests and ruff",
            "run ruff on the tests",
            "run ruff on everything except lib/",
            "run ruff on src/ but not lib/",
            "run ruff on src/ excluding lib/",
            "run ruff on src/ and exclude lib/",
            "run ruff on src/ without lib/",
            "run ruff on src/, skip lib/",
            "run ruff on src/, ignore lib/",
            "Run ruff on src/ EXCEPT lib/",
        ],
    )
    def test_select_does_not_ask(self, task: str) -> None:
        selected = _select(task)
        assert selected["ok"] is True
        assert selected["ask_targets"] is False
        assert selected["args"] == {"paths": []}

    @pytest.mark.parametrize(
        "task",
        ["run ruff on src/", "run ruff on notes.py", "run ruff on exceptions.py"],
    )
    def test_a_plain_ask_still_asks(self, task: str) -> None:
        assert _select(task)["ask_targets"] is True


class TestAProposedPathTheAskNamesIsUsed:
    def test_a_path_that_is_a_token_of_the_ask(self) -> None:
        resolved = _resolve("run ruff check src/app.py", _proposes("src/app.py"))
        assert _line(resolved) == "ruff check src/app.py"
        assert resolved["rejected"] == ""

    @pytest.mark.parametrize(
        ("task", "proposed", "line"),
        [
            ("run ruff on src/", "src/", "ruff check src"),
            ("run ruff check ./src/", "./src/", "ruff check src"),
            ("run ruff check ./src", "./src", "ruff check src"),
            ("run ruff check .", ".", "ruff check ."),
            ("run ruff on src/", "src", "ruff check src"),
            ("run ruff on ./src", "src", "ruff check src"),
            ("run ruff on ./src/", "src/", "ruff check src"),
            ("run ruff on src/", "./src/", "ruff check src"),
            ("run ruff on src/app.py", "./src/app.py", "ruff check src/app.py"),
        ],
    )
    def test_the_path_is_normalized(self, task: str, proposed: str, line: str) -> None:
        assert _line(_resolve(task, _proposes(proposed))) == line

    @pytest.mark.parametrize(
        "task",
        [
            "run ruff check `calc.py`",
            'run ruff check "calc.py"',
            "run ruff check 'calc.py'",
            "run ruff check (calc.py)",
            "run ruff on calc.py.",
            "run ruff on calc.py, please",
        ],
    )
    def test_quotes_backticks_and_sentence_punctuation_are_stripped(
        self, task: str
    ) -> None:
        assert _line(_resolve(task, _proposes("calc.py"))) == "ruff check calc.py"

    def test_two_named_paths(self) -> None:
        resolved = _resolve("run ruff check src/ and lib", _proposes("src/", "lib"))
        assert _line(resolved) == "ruff check src lib"


class TestAnInventedPathRejectsTheWholeProposal:
    def test_a_path_that_is_not_in_the_ask(self) -> None:
        resolved = _resolve("run ruff on the project", _proposes("src/app.py"))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "not_in_ask"

    @pytest.mark.parametrize(
        ("task", "proposed"),
        [
            ("run ruff on src/app.py", "src/app"),
            ("run ruff on src/app.py", "SRC/APP.PY"),
            ("run ruff on src/app.py", "app.py"),
            ("run ruff on .github/", "github"),
            ("run ruff on .github/", "GITHUB"),
        ],
    )
    def test_a_near_miss_is_not_a_match(self, task: str, proposed: str) -> None:
        resolved = _resolve(task, _proposes(proposed))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "not_in_ask"

    def test_one_grounded_and_one_invented_path_is_never_a_narrowing(self) -> None:
        resolved = _resolve("run ruff on src/ and lib/", _proposes("src/", "docs/"))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "not_in_ask"


class TestATokenThatFailsTheRegistryRuleRejectsTheWholeProposal:
    @pytest.mark.parametrize(
        "token", ["../x.py", "-rf", "/abs/x.py", "café/", "a;b", "~/x", "a$b"]
    )
    def test_the_path_rule_is_the_registrys(self, token: str) -> None:
        resolved = _resolve(f"run ruff check {token}", _proposes(token))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "not_a_path"

    def test_one_good_and_one_bad_path_is_whole_project(self) -> None:
        resolved = _resolve("run ruff on src/ ../x.py", _proposes("src/", "../x.py"))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "not_a_path"


class TestOnlyTheClosedFormIsRead:
    @pytest.mark.parametrize(
        "text",
        [
            "src/app.py",
            "The path is src/app.py",
            '["src/app.py"]',
            '{"paths": ["src/app.py"], "note": "x"}',
            '{"files": ["src/app.py"]}',
            '{"paths": "src/app.py"}',
            '{"paths": [1]}',
            '{"paths": [["src/app.py"]]}',
            '{"paths": null}',
            '```json\n{"paths": ["src/app.py"]}\n```',
            "the ask does not name a command to run",
            "{",
        ],
    )
    def test_anything_else_is_the_whole_project(self, text: str) -> None:
        resolved = _resolve("run ruff check src/app.py", _says(text))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "not_closed_form"

    @pytest.mark.parametrize("text", ["", "   ", None])
    def test_no_content_is_the_whole_project(self, text: str | None) -> None:
        resolved = _resolve("run ruff check src/app.py", _says(text))
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "seat_unavailable"


class TestASeatThatDidNotAnswer:
    @pytest.mark.parametrize(
        "seat",
        [
            None,
            {"status": "failed", "response": None, "error": "the model is down"},
            {"status": "skipped"},
        ],
    )
    def test_the_whole_project(self, seat: dict[str, Any] | None) -> None:
        resolved = _resolve("run ruff check src/app.py", seat)
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == "seat_unavailable"


class TestAnEmptyListIsAnAnswer:
    def test_whole_project_and_not_a_rejection(self) -> None:
        resolved = _resolve("run ruff on the project", _proposes())
        assert _line(resolved) == "ruff check ."
        assert resolved["rejected"] == ""


class TestOtherAsksPassThrough:
    def test_a_pytest_ask_is_what_select_said(self) -> None:
        resolved = _resolve("run test_calc.py", None)
        assert _line(resolved) == "pytest -q test_calc.py"
        assert resolved["rejected"] == ""

    def test_a_pytest_ask_ignores_a_seat_answer(self) -> None:
        resolved = _resolve("run the tests", _proposes("src/"))
        assert _line(resolved) == "pytest -q"

    def test_a_refused_ask_keeps_its_refusal(self) -> None:
        resolved = _resolve("run ruff format", None)
        assert resolved["ok"] is False
        assert resolved["reason"] == _select("run ruff format")["reason"]

    def test_a_refused_ask_ignores_a_seat_answer(self) -> None:
        resolved = _resolve("run ruff format src/", _proposes("src/"))
        assert resolved["ok"] is False


# What a correct seat proposes for each row of the ruff rows, and the command
# that runs once resolve has read it. A seat names only what the ask names as
# what to check: a loose "the tests" or an option is no path, and a name the
# registry refuses is still proposed (the seat reads the ask, resolve decides),
# so the command falls back to the whole project. This is the oracle the live
# measurement scores a real seat against.
_ORACLE: dict[str, tuple[list[str], str]] = {
    "run ruff": ([], "ruff check ."),
    "run ruff check": ([], "ruff check ."),
    "run ruff on the project": ([], "ruff check ."),
    "run ruff on src/": (["src/"], "ruff check src"),
    "run ruff check src/": (["src/"], "ruff check src"),
    "run ruff check src": (["src"], "ruff check src"),
    # "tests" reads as the pytest phrasing, so select abstains here too
    "run ruff check src/ and tests": ([], "ruff check ."),
    "run ruff on calc.py": (["calc.py"], "ruff check calc.py"),
    "run ruff on test_calc.py": (["test_calc.py"], "ruff check test_calc.py"),
    "run ruff check .": ([], "ruff check ."),
    "run ruff check ./src/": (["./src/"], "ruff check src"),
    "run ruff check .github/": ([".github/"], "ruff check .github"),
    "run ruff check ../x.py": (["../x.py"], "ruff check ."),
    "run ruff check /abs/x.py": (["/abs/x.py"], "ruff check ."),
    'run ruff check "x y.py"': (["x y.py"], "ruff check ."),
    "run ruff check `calc.py`": (["calc.py"], "ruff check calc.py"),
    "run the ruff linter": ([], "ruff check ."),
    "run ruff on src/ but not tests/": ([], "ruff check ."),
    "run ruff on everything except tests/": ([], "ruff check ."),
    "run ruff -- that is the linter": ([], "ruff check ."),
    "run ruff (see https://docs.astral.sh/ruff/)": ([], "ruff check ."),
    "run ruff check --select E": ([], "ruff check ."),
    "run ruff -q": ([], "ruff check ."),
    "run ruff check src::x": (["src::x"], "ruff check ."),
    "run ruff, format it afterwards": ([], "ruff check ."),
    "please run ruff": ([], "ruff check ."),
    "Please, run ruff on the tests": ([], "ruff check ."),
    "rerun ruff": ([], "ruff check ."),
    "execute ruff check": ([], "ruff check ."),
    "run ruff on std::vector.py": (["std::vector.py"], "ruff check ."),
    "run ruff on café/": (["café/"], "ruff check ."),
    "run ruff and tell me what it finds": ([], "ruff check ."),
    "run the tests and ruff": ([], "ruff check ."),
    "run ruff on the tests": ([], "ruff check ."),
    "run ruff w/ the default rules": ([], "ruff check ."),
}


# Rows whose ask the seat is never given: select abstains (see the tests above).
_NOT_ASKED = {
    "run ruff check src/ and tests",
    "run ruff on src/ but not tests/",
    "run ruff on everything except tests/",
    "Please, run ruff on the tests",
    "run the tests and ruff",
    "run ruff on the tests",
}


def test_the_oracle_has_a_row_for_every_ruff_ask() -> None:
    assert list(_ORACLE) == _RUFF_RUNS


@pytest.mark.parametrize("task", _RUFF_RUNS)
def test_an_empty_seat_leaves_every_ruff_ask_on_the_whole_project(task: str) -> None:
    resolved, asked = _through_shape(task, lambda _task: _proposes())
    assert _line(resolved) == "ruff check ."
    assert asked == (0 if task in _NOT_ASKED else 1)


@pytest.mark.parametrize("task", _RUFF_RUNS)
def test_a_seat_that_proposes_what_the_ask_names_runs_it(task: str) -> None:
    proposed, expected = _ORACLE[task]
    resolved, _ = _through_shape(task, lambda _task: _proposes(*proposed))
    assert _line(resolved) == expected


def test_no_pytest_ask_reaches_the_seat() -> None:
    seen: list[str] = []

    def seat(task: str) -> dict[str, Any]:
        seen.append(task)
        return _proposes("src/")

    asked = [_through_shape(task, seat)[1] for task in _CORPUS]
    assert asked == [0] * len(_CORPUS)
    assert seen == []


class TestTheScriptsEndToEnd:
    """The real scripts as processes: the stdin envelope in, JSON out."""

    def _run(self, task: str, seat: dict[str, Any] | None) -> dict[str, Any]:
        selected = _script(SELECT, {"input_data": task})
        deps: dict[str, Any] = {"select": {"response": json.dumps(selected)}}
        if seat is not None:
            deps["targets"] = seat
        return _script(RESOLVE, {"input_data": task, "dependencies": deps})

    def test_the_four_outcomes(self) -> None:
        cases = [
            ("run ruff check src/app.py", _proposes("src/app.py")),
            ("run ruff check src/app.py", _proposes("lib/x.py")),
            ("run ruff check src/app.py", {"status": "skipped"}),
            ("run ruff format", None),
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            used, rejected, skipped, refused = pool.map(
                lambda case: self._run(*case), cases
            )
        assert used["args"] == {"paths": ["src/app.py"]}
        assert used["rejected"] == ""
        assert rejected["args"] == {"paths": []}
        assert rejected["rejected"] == "not_in_ask"
        assert skipped["args"] == {"paths": []}
        assert skipped["rejected"] == "seat_unavailable"
        assert refused["ok"] is False
        assert "ruff check" in refused["reason"]
