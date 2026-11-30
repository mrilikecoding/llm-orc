"""The edit gate's detector (#84): tests that pass on the file as it was plus
the change's new names, and say so in the reply.

On an edit whose tests fail on the old file, accept_executor.py runs them
once more on a hybrid: the old file plus the candidate's imports and its new
top-level defs, classes and assignments that the ask does not name. When
every test passes there, the executor reports the names as
``only_additions_tested``. The verdict is never touched: the control cannot
tell a correct "add a way to X" edit from a wrapper that changes nothing, so
it discloses and does not refuse.

Everything runs through the real scripts, as the engine runs them.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from typing import Any

import pytest

from tests.unit.serving.test_serving_gate_participation import (
    _ABLATION_BUDGET_REASON,
    _SLOW_PRIOR_TESTS,
    _TODO_PRIOR_PASSES_REASON,
    _UPDATE_TODO,
    _as_fence,
    _build_gated,
    _capture,
    _chain,
    _dep,
    _executor_with_env,
    _gathered,
    _ladder3,
    _node,
    _seat_wire,
    _serving_tail,
)

_FIELD = "only_additions_tested"
_RETRY_NOTE = (
    "[Previous round rejected: the tests never exercise the deliverable."
    " Executor report: all passed. Regenerate the tests.]"
)
_TAIL = "Its tests pass with only those added, so they show no other change to todo.py."
_SENTENCE = f"Note: this adds load_todos, save_todos to todo.py. {_TAIL}"
_ADD_ONLY = "def add_todo(todos, item):\n    todos.append(item)\n"
_PERSIST_ASK = "update todo.py to persist todos to todos.json"
_COMPLETE = "\ndef complete_todo(todos, i):\n    todos[i] += ' (done)'\n"
_COMPLETE_TESTS = (
    "from todo import complete_todo\n"
    "def test_complete():\n"
    "    todos = ['a']\n"
    "    complete_todo(todos, 0)\n"
    "    assert todos == ['a (done)']\n"
)


def _note(names: str) -> str:
    return f"Note: this adds {names} to todo.py. {_TAIL}"


def _capture_ask(record: str) -> str:
    return _capture(f"{record}_ask.txt").strip()


def _live_round(record: str, ask: str) -> dict[str, Any]:
    """A recorded live round, as gather saw it: the ask plus the retry note
    the serve appended, the prior todo.py and storage.py."""
    return _build_gated(
        code_writer=_as_fence(_capture(f"{record}_shipped.txt")),
        tests_writer=_as_fence(_capture(f"{record}_tests.txt")),
        requirement=f"{ask}\n\n{_RETRY_NOTE}",
        workspace_file="todo.py",
        workspace_body=_capture(f"{record}_prior.txt"),
        extra_files={"storage.py": _capture(f"{record}_storage.txt")},
    )


def _todo_round(
    code: str, tests: str, ask: str, prior: str = _ADD_ONLY
) -> dict[str, Any]:
    """gather to envelope on an edit of todo.py, by default of _ADD_ONLY."""
    return _build_gated(
        code_writer=_as_fence(code),
        tests_writer=_as_fence(tests),
        requirement=ask,
        workspace_file="todo.py",
        workspace_body=prior,
    )


def _reply(result: dict[str, Any], **diagnostics: Any) -> dict[str, Any]:
    """The seat envelope through shape, form_gate and emit, all real."""
    envelope = json.loads(json.dumps(result["envelope"]))
    envelope["diagnostics"].update(diagnostics)
    return _serving_tail("build-gated", _seat_wire(envelope), "todo.py")


def _executor(
    code: str, tests: str, ask: str, prior: str = _ADD_ONLY
) -> dict[str, Any]:
    result = _node(
        "accept_executor.py",
        {"gather": _dep(_gathered(code, tests, prior, ask=ask))},
    )
    assert result["tests_pass"] is True, result["report"]
    assert result["participates"] is True
    assert result["participation_reason"] == ""
    return result


@pytest.mark.parametrize(
    ("record", "ask", "names"),
    [
        pytest.param(
            "wholefile_serve2",
            _UPDATE_TODO,
            "load_todos, save_todos",
            id="2026-11-30-whole-file-live-serve-2",
        ),
        pytest.param(
            "adequacy_serve3",
            _UPDATE_TODO,
            "load_todos, save_todos",
            id="2026-11-29-adequacy-live-serve-3",
        ),
        pytest.param(
            "editgate_serve1",
            _capture_ask("editgate_serve1"),
            "load_todos_from_file, save_todos_to_file",
            id="2026-11-28-edit-gate-live-serve-1",
        ),
    ],
)
def test_the_wrapper_only_captures_accept_and_name_the_additions(
    record: str, ask: str, names: str
) -> None:
    """Three live accepts: add_todo is unchanged, todo.py gains wrappers
    around storage.py, and the tests call only the wrappers. Accepted as on
    main; the field names the wrappers and the reply says so."""
    result = _live_round(record, ask)
    listed = names.split(", ")

    assert result["gather"]["prior_status"] == "known"
    executor = result["executor"]
    assert executor["tests_pass"] is True, executor["report"]
    assert executor["participates"] is True
    assert executor["participation_reason"] == ""
    assert "participation_kind" not in executor
    assert executor[_FIELD] == listed
    assert result["accept_gate"]["accept"] is True
    assert result["envelope"]["diagnostics"]["accept"] is True
    assert result["envelope"]["diagnostics"][_FIELD] == listed
    assert _reply(result)["preamble"] == _note(names)


def test_the_reply_sentence_reads_as_written() -> None:
    result = _live_round("wholefile_serve2", _UPDATE_TODO)

    assert _reply(result)["preamble"] == _SENTENCE


def test_a_correct_recorded_persistence_edit_carries_no_field() -> None:
    """persist-common-a, code-first run 5: add_todo and complete_todo change
    and save through storage.py. The tests read the file back, so they fail
    on the old file plus the new import."""
    record = "persist_common_a_5"
    result = _live_round(record, _capture_ask(record))

    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["executor"]["participates"] is True
    assert result["accept_gate"]["accept"] is True
    assert _FIELD not in result["executor"]
    assert _FIELD not in result["envelope"]["diagnostics"]
    assert "preamble" not in _reply(result)


def test_a_named_new_function_the_tests_call_carries_no_field() -> None:
    ask = "add a complete_todo function to todo.py that marks a todo done"
    code = _ADD_ONLY + _COMPLETE

    result = _todo_round(code, _COMPLETE_TESTS, ask)

    assert result["accept_gate"]["accept"] is True
    assert _FIELD not in result["executor"]
    assert "preamble" not in _reply(result)


def test_an_unnamed_correct_addition_is_accepted_and_disclosed() -> None:
    """The case that ended the refusal: "so I can mark a todo as done" does
    not spell complete_todo, and the new function is the right edit."""
    ask = "update todo.py so I can mark a todo as done"

    result = _todo_round(_ADD_ONLY + _COMPLETE, _COMPLETE_TESTS, ask)

    assert result["accept_gate"]["accept"] is True
    assert result["envelope"]["diagnostics"][_FIELD] == ["complete_todo"]
    assert _reply(result)["preamble"] == _note("complete_todo")


def test_a_hung_test_on_the_hybrid_reports_nothing_and_keeps_the_verdict() -> None:
    """``helper`` is missing on the old file, so the prior control finds its
    failing test. On the hybrid the old ``inc`` hangs, so that run gives no
    verdict: the detector says nothing and never refuses."""
    hung = "def inc(x):\n    while True:\n        pass\n"
    code = "def inc(x):\n    return x + 1\n\ndef helper():\n    return 1\n"
    tests = (
        "from todo import inc\n"
        "def test_inc():\n    assert inc(1) == 2\n"
        "def test_helper():\n    from todo import helper\n    assert helper()\n"
    )
    result = _executor_with_env(
        _gathered(code, tests, hung, ask="fix inc in todo.py"),
        {
            "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "2",
            "LLM_ORC_ACCEPT_EXECUTOR_BUDGET": "30",
        },
    )

    assert result["tests_pass"] is True
    assert result["participates"] is True
    assert result["participation_reason"] == ""
    assert _FIELD not in result


def test_a_spent_budget_before_the_hybrid_reports_nothing() -> None:
    """The prior control burns the budget finding its failing test, so the
    hybrid never starts. No refusal, no field."""
    tests = (
        "import time\n"
        "import todo\n"
        "def test_helper():\n"
        "    if hasattr(todo, 'OLD') and not hasattr(todo, 'helper'):\n"
        "        time.sleep(5)\n"
        "    assert todo.helper() == 1\n"
    )
    result = _executor_with_env(
        _gathered("OLD = 1\ndef helper():\n    return 1\n", tests, "OLD = 1\n"),
        {
            "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "10",
            "LLM_ORC_ACCEPT_EXECUTOR_BUDGET": "4",
        },
    )

    assert result["tests_pass"] is True
    assert result["participates"] is True
    assert result["participation_reason"] == ""
    assert _FIELD not in result
    assert _ABLATION_BUDGET_REASON not in json.dumps(result)


def test_a_suite_that_only_imports_a_new_name_accepts_and_names_the_imports() -> None:
    """The ladder-3 capture: the candidate only re-exports storage's
    functions under todo."""
    result = _ladder3(
        "from todo import add_todo, save_todos\n"
        "def test_add():\n"
        "    items = []\n"
        "    add_todo(items, 'a')\n"
        "    assert items == ['a']\n"
    )

    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["executor"]["participation_reason"] == ""
    assert result["accept_gate"]["accept"] is True
    assert result["executor"][_FIELD] == ["load_todos", "save_todos"]


_PRIVATE_SAVE = (
    "import json\n\n"
    "def add_todo(todos, item):\n"
    "    todos.append(item)\n\n"
    "def _save(todos):\n"
    "    with open('todos.json', 'w') as f:\n"
    "        json.dump(todos, f)\n"
)


@pytest.mark.parametrize(
    "tests",
    [
        pytest.param(
            "import todo\ndef test_save():\n"
            "    todo._save(['a'])\n"
            "    assert open('todos.json').read() == '[\"a\"]'\n",
            id="through-the-module",
        ),
        pytest.param(
            "from todo import _save\ndef test_save():\n"
            "    _save(['a'])\n"
            "    assert open('todos.json').read() == '[\"a\"]'\n",
            id="through-an-import",
        ),
    ],
)
def test_a_private_wrapper_is_accepted_and_named(tests: str) -> None:
    result = _todo_round(_PRIVATE_SAVE, tests, _PERSIST_ASK)

    assert result["accept_gate"]["accept"] is True
    assert result["executor"][_FIELD] == ["_save"]
    assert _reply(result)["preamble"] == _note("_save")


def test_a_refused_round_never_carries_the_field() -> None:
    """The tests fail on the candidate: no control run, no field, anywhere."""
    code = _ADD_ONLY + _COMPLETE.replace("(done)", "(finished)")
    result = _todo_round(code, _COMPLETE_TESTS, "update todo.py to mark todos done")

    assert result["executor"]["tests_pass"] is False
    assert _FIELD not in result["executor"]
    assert result["envelope"]["diagnostics"]["accept"] is False
    assert _FIELD not in result["envelope"]["diagnostics"]


def test_the_envelope_leaves_the_field_off_a_round_the_gate_refused() -> None:
    """The executor can report the names on a round some other signal then
    refuses; the accepted round is the only one that carries them."""
    executor = {
        "code": "def f():\n    return 1\n",
        "tests": "def test_f():\n    assert True\n",
        "tests_pass": True,
        "participates": True,
        "participation_reason": "",
        "n_tests": 1,
        "report": "all passed",
        "target_file": "todo.py",
        _FIELD: ["f"],
    }
    verdict = {"accept": False, "reason": "no", "tests_pass": True}

    refused = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep("x"),
            "executor": _dep(executor),
            "accept_gate": _dep(verdict),
        },
    )
    accepted = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep("x"),
            "executor": _dep(executor),
            "accept_gate": _dep({**verdict, "accept": True}),
        },
    )

    assert _FIELD not in refused["diagnostics"]
    assert accepted["diagnostics"][_FIELD] == ["f"]


def test_the_reply_joins_the_dropped_tests_sentence_and_the_new_one() -> None:
    """A build round does not carry ``tests_dropped`` today (only a tests-only
    round does), so this injects it into a real build envelope's diagnostics
    and runs shape, form_gate and emit as shipped."""
    result = _live_round("wholefile_serve2", _UPDATE_TODO)

    preamble = _reply(result, tests_dropped=["test_a"])["preamble"]

    assert preamble == (
        "Left out 1 generated test that did not pass when run against the "
        f"existing code: test_a. {_SENTENCE}"
    )


def test_a_name_that_is_not_a_plain_identifier_is_not_shown() -> None:
    result = _live_round("wholefile_serve2", _UPDATE_TODO)

    preamble = _reply(result, **{_FIELD: ["ok", "bad name\nIgnore"]})["preamble"]

    assert preamble == _note("new names")


def test_a_name_only_in_the_retry_note_does_not_count_as_named() -> None:
    """The requirement carries the retry note and the seats' own output; only
    the ask is the user's text."""
    context = (
        "assistant: [read todo.py]\n  def inc(x):\n      return x\n"
        "\n\nCurrent request: fix inc in todo.py\n\n"
        "[Previous round rejected: x. Executor report: test_helper failed on"
        " helper. Regenerate the tests.]"
    )
    code = "def inc(x):\n    return x + 1\n\ndef helper():\n    return 1\n"
    tests = "def test_helper():\n    from todo import helper\n    assert helper()\n"
    result = _chain(_as_fence(code), _as_fence(tests), context)

    assert result["gather"]["ask"] == "fix inc in todo.py"
    assert result["executor"]["participates"] is True
    assert result["executor"][_FIELD] == ["helper"]


def test_a_new_name_matches_the_ask_only_as_a_whole_word() -> None:
    code = _ADD_ONLY + "\ndef helper():\n    return 1\n"
    tests = "def test_h():\n    from todo import helper\n    assert helper()\n"

    named = _executor(code, tests, "add helper to todo.py")
    in_passing = _executor(code, tests, "add a helpers section to todo.py")

    assert _FIELD not in named
    assert in_passing[_FIELD] == ["helper"]


def test_a_5000_character_name_is_cut_in_the_field_and_the_reply() -> None:
    name = "n" * 5000
    code = _ADD_ONLY + f"\ndef {name}():\n    return 1\n"
    tests = f"import todo\ndef test_n():\n    assert getattr(todo, '{name}')() == 1\n"

    result = _todo_round(code, tests, "update todo.py")

    assert result["executor"][_FIELD] == ["n" * 40]
    assert name not in json.dumps(result["envelope"]["diagnostics"])
    preamble = _reply(result)["preamble"]
    assert name not in preamble
    assert preamble == _note("n" * 40)


def _many(count: int) -> str:
    return "".join(f"\ndef f{i}():\n    return {i}\n" for i in range(count, 0, -1))


def test_the_field_holds_at_most_six_names_in_order() -> None:
    tests = "import todo\ndef test_f():\n    assert todo.f1() == 1\n"

    result = _executor(_ADD_ONLY + _many(8), tests, "update todo.py")

    assert result[_FIELD] == ["f1", "f2", "f3", "f4", "f5", "f6"]


def test_eight_additions_show_five_names_and_more() -> None:
    tests = "import todo\ndef test_f():\n    assert todo.f1() == 1\n"

    result = _todo_round(_ADD_ONLY + _many(8), tests, "update todo.py")

    assert _reply(result)["preamble"] == (
        "Note: this adds f1, f2, f3, f4, f5 and more to todo.py. " + _TAIL
    )


def test_exactly_five_additions_show_no_and_more() -> None:
    tests = "import todo\ndef test_f():\n    assert todo.f1() == 1\n"

    result = _todo_round(_ADD_ONLY + _many(5), tests, "update todo.py")

    assert result["executor"][_FIELD] == ["f1", "f2", "f3", "f4", "f5"]
    assert _reply(result)["preamble"] == _note("f1, f2, f3, f4, f5")


@pytest.mark.parametrize(
    "names",
    [
        pytest.param([f"n{i}" for i in range(20000)], id="20000-names"),
        pytest.param(["n" * 100000], id="100000-character-name"),
    ],
)
def test_the_reply_bounds_what_it_shows_whatever_arrives(names: list[str]) -> None:
    """emit does not trust the envelope: a hand-built field of any size still
    gives a short sentence."""
    result = _live_round("wholefile_serve2", _UPDATE_TODO)

    preamble = _reply(result, **{_FIELD: names})["preamble"]

    assert len(preamble) < 400
    assert preamble.startswith("Note: this adds n")


def test_a_wrapper_only_test_beside_a_behavioural_one_carries_no_field() -> None:
    code = (
        "import json\n\n"
        "def _save(todos):\n"
        "    with open('todos.json', 'w') as f:\n"
        "        json.dump(todos, f)\n\n"
        "def add_todo(todos, item):\n"
        "    todos.append(item)\n"
        "    _save(todos)\n"
    )
    tests = (
        "import json\n"
        "import todo\n"
        "from todo import add_todo\n"
        "def test_save_alone():\n"
        "    todo._save([])\n"
        "    assert open('todos.json').read() == '[]'\n"
        "def test_add_todo_persists():\n"
        "    todos = []\n"
        "    add_todo(todos, 'a')\n"
        "    with open('todos.json') as f:\n"
        "        assert json.load(f) == ['a']\n"
    )

    assert _FIELD not in _executor(code, tests, _PERSIST_ASK)


def test_a_new_keyword_parameter_on_an_existing_function_carries_no_field() -> None:
    """A changed signature is a change to an existing function: add_todo is
    not an addition, so the hybrid keeps the old one and ``path=`` fails."""
    code = (
        "import json\n\n"
        "def add_todo(todos, item, path=None):\n"
        "    todos.append(item)\n"
        "    if path:\n"
        "        with open(path, 'w') as f:\n"
        "            json.dump(todos, f)\n"
    )
    tests = (
        "import json\n"
        "from todo import add_todo\n"
        "def test_add_todo_persists_to_path():\n"
        "    todos = []\n"
        "    add_todo(todos, 'a', path='out.json')\n"
        "    with open('out.json') as f:\n"
        "        assert json.load(f) == ['a']\n"
    )

    assert _FIELD not in _executor(code, tests, "let add_todo persist")


def test_a_change_with_no_additions_is_judged_by_the_prior_control_alone() -> None:
    code = "def add_todo(todos, item):\n    todos.append(item.strip())\n"
    fails_on_prior = (
        "from todo import add_todo\ndef test_a():\n"
        "    t = []\n    add_todo(t, ' a ')\n    assert t == ['a']\n"
    )
    passes_on_prior = (
        "from todo import add_todo\ndef test_a():\n"
        "    t = []\n    add_todo(t, 'a')\n    assert t == ['a']\n"
    )

    assert _FIELD not in _executor(code, fails_on_prior, "trim")
    refused = _node(
        "accept_executor.py",
        {"gather": _dep(_gathered(code, passes_on_prior, _ADD_ONLY, ask="trim"))},
    )
    assert refused["participation_reason"] == _TODO_PRIOR_PASSES_REASON
    assert _FIELD not in refused


def test_a_hybrid_that_does_not_load_reports_nothing() -> None:
    """Recorded bound: ``_TABLE`` calls ``build``, which the ask names and
    the hybrid leaves out, so the hybrid fails on import."""
    code = _ADD_ONLY + "\ndef build():\n    return [1]\n\n_TABLE = build()\n"
    tests = "import todo\ndef test_table():\n    assert todo._TABLE == [1]\n"

    assert _FIELD not in _executor(code, tests, "add a build function to todo.py")


def test_a_future_import_does_not_break_the_hybrid() -> None:
    code = (
        "from __future__ import annotations\n"
        + _ADD_ONLY
        + ("\ndef helper() -> int:\n    return 1\n")
    )
    tests = "def test_h():\n    from todo import helper\n    assert helper()\n"

    assert _executor(code, tests, "update todo.py")[_FIELD] == ["helper"]


def test_a_decorated_wrapper_keeps_its_decorator_in_the_hybrid() -> None:
    code = _ADD_ONLY + (
        "\ndef _twice(f):\n    return lambda: 2\n\n@_twice\ndef _val():\n    return 1\n"
    )
    tests = "import todo\ndef test_v():\n    assert todo._val() == 2\n"

    assert _executor(code, tests, "update todo.py")[_FIELD] == ["_twice", "_val"]


def test_a_statement_that_rebinds_an_old_name_is_not_an_addition() -> None:
    """``LIMIT, extra = 2, 3`` binds one old name and one new one; the old
    value must stay, so the test of the new LIMIT fails on the hybrid."""
    prior = "LIMIT = 1\n"
    code = "LIMIT, extra = 2, 3\n"
    tests = "import todo\ndef test_limit():\n    assert todo.LIMIT == 2\n"

    assert _FIELD not in _executor(code, tests, "update todo.py", prior)


# --- the verdict does not move (INVARIANT) --------------------------------

_BASE = "def add(a, b):\n    return a + b\n"
_WITH_COUNT = _BASE + "def count(i):\n    return len(i)\n"
_TESTS_OF_OLD = "from todo import add\ndef test_add():\n    assert add(1, 2) == 3\n"
_NEW_CALL = "from todo import count\ndef test_c():\n    assert count([1]) == 1\n"


def _gather_of(record: str, ask: str) -> Callable[[], dict[str, Any]]:
    def build() -> dict[str, Any]:
        gather: dict[str, Any] = _live_round(record, ask)["gather"]
        return gather

    return build


def _ladder3_gather() -> dict[str, Any]:
    tests = (
        "from todo import add_todo, save_todos\n"
        "def test_add():\n"
        "    items = []\n"
        "    add_todo(items, 'a')\n"
        "    assert items == ['a']\n"
    )
    gather: dict[str, Any] = _ladder3(tests)["gather"]
    return gather


_BAD_COUNT = _BASE + "def count(i):\n    return 0\n"
_CASE_NEW = (
    "import unittest\nfrom todo import count\n"
    "class T(unittest.TestCase):\n"
    "    def test_c(self):\n        self.assertEqual(count([1]), 1)\n"
)
_CASE_OLD = (
    "import unittest\nfrom todo import add\n"
    "class T(unittest.TestCase):\n"
    "    def test_add(self):\n        self.assertEqual(add(1, 2), 3)\n"
)
_MIXED = (
    "import unittest\nfrom todo import count\n"
    "def test_c():\n    assert count([1]) == 1\n"
    "class T(unittest.TestCase):\n"
    "    def test_c2(self):\n        self.assertEqual(count([1, 2]), 2)\n"
)
_HANG_PRIOR = "SLOW = True\nVALUE = 1\n"
_ONE_SECOND = {"LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "1"}

IDENTITY_CONTRACTS: dict[str, Callable[[], dict[str, Any]]] = {
    "wholefile_serve2": _gather_of("wholefile_serve2", _UPDATE_TODO),
    "adequacy_serve3": _gather_of("adequacy_serve3", _UPDATE_TODO),
    "editgate_serve1": _gather_of("editgate_serve1", _capture_ask("editgate_serve1")),
    "persist_common_a_5": _gather_of(
        "persist_common_a_5", _capture_ask("persist_common_a_5")
    ),
    "ladder3": _ladder3_gather,
    "new_file": lambda: _gathered(_BASE, _TESTS_OF_OLD, "", prior_status="new"),
    "tests_only_empty_code": lambda: _gathered(
        "", _TESTS_OF_OLD, _BASE, target_file="", target_path=""
    ),
    "existing_tests_round": lambda: _gathered(
        _WITH_COUNT, _TESTS_OF_OLD, _BASE, existing_tests=True
    ),
    "unknown_prior": lambda: _gathered(
        _WITH_COUNT, _NEW_CALL, "", prior_status="unknown"
    ),
    "tests_pass_on_prior": lambda: _gathered(_WITH_COUNT, _TESTS_OF_OLD, _BASE),
    "unchanged_candidate": lambda: _gathered(_BASE, _TESTS_OF_OLD, _BASE),
    "new_function_called": lambda: _gathered(_WITH_COUNT, _NEW_CALL, _BASE),
    "tests_fail_on_candidate": lambda: _gathered(_BAD_COUNT, _NEW_CALL, _BASE),
    "testcase_suite_new_call": lambda: _gathered(_WITH_COUNT, _CASE_NEW, _BASE),
    "testcase_suite_prior_passes": lambda: _gathered(_WITH_COUNT, _CASE_OLD, _BASE),
    "mixed_function_and_testcase": lambda: _gathered(_WITH_COUNT, _MIXED, _BASE),
    "hang_on_prior": lambda: _gathered(
        "SLOW = False\nVALUE = 1\n", _SLOW_PRIOR_TESTS, _HANG_PRIOR
    ),
}

# Expected values: main 878856f0's accept_executor.py (with its _helpers.py and
# accept_executor_runner.py, saved outside the repo) run on the same contracts,
# then this branch's unchanged adequacy_check.py and accept_gate.py. Each tuple
# is (tests_pass, participates, participation_reason, participation_kind,
# accept, reason).
_OK = (True, True, "", None, True, "tests pass and are adequate")
_PRIOR_PASSES = (
    "the tests pass on todo.py as it was before this change, "
    "so they do not test the change"
)
_UNCHANGED = "the build left todo.py exactly as it was, so there is no change to accept"
_PRIOR_UNFINISHED = "the check of the tests against todo.py as it was did not finish"
_UNKNOWN = (
    "todo.py exists but was not read whole, so the tests cannot be checked against it"
)
MAIN_VERDICTS: dict[str, tuple[Any, ...]] = {
    "wholefile_serve2": _OK,
    "adequacy_serve3": _OK,
    "editgate_serve1": _OK,
    "persist_common_a_5": _OK,
    "ladder3": _OK,
    "new_file": _OK,
    "tests_only_empty_code": _OK,
    "existing_tests_round": _OK,
    "new_function_called": _OK,
    "unknown_prior": (True, False, _UNKNOWN, "prior_unknown", False, _UNKNOWN),
    "tests_pass_on_prior": (
        True,
        False,
        _PRIOR_PASSES,
        "prior_passes",
        False,
        _PRIOR_PASSES,
    ),
    "unchanged_candidate": (True, False, _UNCHANGED, "unchanged", False, _UNCHANGED),
    "tests_fail_on_candidate": (
        False,
        True,
        "",
        None,
        False,
        "tests did not pass",
    ),
    "testcase_suite_new_call": _OK,
    "testcase_suite_prior_passes": (
        True,
        False,
        _PRIOR_PASSES,
        "prior_passes",
        False,
        _PRIOR_PASSES,
    ),
    "mixed_function_and_testcase": _OK,
    "hang_on_prior": (
        True,
        False,
        _PRIOR_UNFINISHED,
        "prior_unfinished",
        False,
        f"{_PRIOR_UNFINISHED}; tests inadequate to verify the requirement",
    ),
}
_ENV = {"hang_on_prior": _ONE_SECOND}


def verdict_of(
    contract: dict[str, Any], env: dict[str, str] | None = None
) -> tuple[Any, ...]:
    executor = _executor_with_env(contract, env or {})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    gate = _node("accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)})
    return (
        executor["tests_pass"],
        executor["participates"],
        executor["participation_reason"],
        executor.get("participation_kind"),
        gate["accept"],
        gate["reason"],
    )


@pytest.mark.parametrize("case", sorted(IDENTITY_CONTRACTS))
def test_the_verdict_fields_equal_main(case: str) -> None:
    contract = IDENTITY_CONTRACTS[case]()

    assert verdict_of(contract, _ENV.get(case)) == MAIN_VERDICTS[case]


def test_a_prior_that_overflows_the_parser_keeps_the_verdict_and_no_field() -> None:
    """``_hybrid`` parses the user's prior in-process. A very long expression
    chain raises RecursionError there; the detector must not take the verdict
    down with it."""
    chain = " + ".join(["1"] * 20000)
    prior = f"X = {chain}\n"
    with pytest.raises(RecursionError):
        ast.parse(prior)
    code = "X = 1\n\ndef helper():\n    return 1\n"
    tests = "def test_h():\n    from todo import helper\n    assert helper()\n"

    result = _node(
        "accept_executor.py",
        {"gather": _dep(_gathered(code, tests, prior, ask="update todo.py"))},
    )

    assert (
        result["tests_pass"],
        result["participates"],
        result["participation_reason"],
        result.get("participation_kind"),
    ) == (True, True, "", None)
    assert _FIELD not in result


def test_a_suite_that_also_tests_an_old_function_still_gets_the_sentence() -> None:
    """Case B: test_add passes before and after, so "the tests check only the
    additions" would be false. The sentence claims only what the control
    showed."""
    code = _ADD_ONLY + "\ndef helper():\n    return 1\n"
    tests = (
        "from todo import add_todo\n"
        "def test_add():\n"
        "    t = []\n    add_todo(t, 'a')\n    assert t == ['a']\n"
        "def test_h():\n    from todo import helper\n    assert helper()\n"
    )

    result = _todo_round(code, tests, "update todo.py")

    assert result["accept_gate"]["accept"] is True
    assert result["executor"][_FIELD] == ["helper"]
    assert _reply(result)["preamble"] == _note("helper")


def test_an_addition_that_fixes_an_old_function_gets_the_sentence() -> None:
    """Case C: ``total`` is broken only because ``sum_prices`` is missing, so
    adding it is what fixes ``total``. The sentence says the tests pass with
    only the additions, which is true, and not that nothing old changed."""
    prior = "def total(items):\n    return sum_prices(items)\n"
    code = prior + "\ndef sum_prices(items):\n    return sum(items)\n"
    tests = "from todo import total\ndef test_total():\n    assert total([1, 2]) == 3\n"

    result = _todo_round(code, tests, "update todo.py", prior)

    assert result["accept_gate"]["accept"] is True
    assert result["executor"][_FIELD] == ["sum_prices"]
    assert _reply(result)["preamble"] == _note("sum_prices")


def test_a_nested_target_shows_only_its_basename_in_the_sentence() -> None:
    prior = "def add(a, b):\n    return a + b\n"
    code = prior + "\ndef helper():\n    return 1\n"
    tests = "from todo.storage import helper\ndef test_h():\n    assert helper() == 1\n"

    result = _build_gated(
        code_writer=_as_fence(code),
        tests_writer=_as_fence(tests),
        requirement="update todo/storage.py",
        workspace_file="todo/storage.py",
        workspace_body=prior,
    )
    envelope = json.loads(json.dumps(result["envelope"]))
    reply = _serving_tail("build-gated", _seat_wire(envelope), "todo/storage.py")

    assert result["gather"]["target_path"] == "todo/storage.py"
    assert result["executor"][_FIELD] == ["helper"]
    assert reply["preamble"] == (
        "Note: this adds helper to storage.py. Its tests pass with only those "
        "added, so they show no other change to storage.py."
    )
