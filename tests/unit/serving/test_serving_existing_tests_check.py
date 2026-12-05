"""An accepted edit says when it breaks an existing test of the workspace.

Recorded 2026-12-03 (edit battery, ask o, runs 2 and 3): "Rename
TodoStore.complete to mark_done and update every caller, including the
tests." The serve read only ``todo/storage.py``, the round's own tests called
``mark_done`` and passed, and the reply was "Wrote todo/storage.py." while
``tests/test_storage.py::test_complete_marks_done`` still called ``complete``.

``existing_tests_check.py`` is the node that says so: when the target's own
test file is in the workspace, it runs that file with real pytest on the
candidate, and on the file as it was when the candidate fails something. The
verdict is never touched and nothing is retried: the round is accepted, and
the reply carries a one-sentence notice ahead of the write (the preamble the
edit gate's new-names note already uses). These pins drive the real scripts as
the engine runs them (gather, executor, judge, accept_gate, check, envelope,
shape, form_gate, emit).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.unit.serving.test_serving_gate_participation import (
    _seat_wire,
    _serving_tail,
)

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"

STORAGE = '''\
"""JSON-backed todo storage."""

from __future__ import annotations

import json
from pathlib import Path


class TodoStore:
    """Persist todos as a list of dicts in a JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _load(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, todos: list[dict]) -> None:
        self.path.write_text(json.dumps(todos, indent=2), encoding="utf-8")

    def add(self, text: str) -> dict:
        todos = self._load()
        todo = {"id": len(todos) + 1, "text": text, "done": False}
        todos.append(todo)
        self._save(todos)
        return todo

    def list(self) -> list[dict]:
        return self._load()

    def complete(self, todo_id: int) -> dict:
        todos = self._load()
        for todo in todos:
            if todo["id"] == todo_id:
                todo["done"] = True
                self._save(todos)
                return todo
        raise KeyError(todo_id)
'''
RENAMED = STORAGE.replace("def complete(", "def mark_done(")
# the round's own tests, as the test-writer wrote them for the rename
RENAME_TESTS = (
    "def test_mark_done_marks_the_todo():\n"
    '    store = TodoStore("t.json")\n'
    '    store.add("a")\n'
    '    assert store.mark_done(1)["done"] is True\n'
    '    Path("t.json").unlink()\n'
)
ASK = (
    "Rename TodoStore.complete in todo/storage.py to mark_done, so that "
    "complete no longer exists, and update every caller, including the tests. "
    "Behavior must not change."
)
CALLS_COMPLETE = """\
from todo.storage import TodoStore


def test_add_assigns_incrementing_ids(tmp_path):
    store = TodoStore(tmp_path / "t.json")
    assert store.add("a")["id"] == 1
    assert store.add("b")["id"] == 2


def test_complete_marks_done(tmp_path):
    store = TodoStore(tmp_path / "t.json")
    store.add("a")
    assert store.complete(1)["done"] is True
"""
LEAVES_COMPLETE_ALONE = """\
from todo.storage import TodoStore


def test_add_assigns_incrementing_ids(tmp_path):
    store = TodoStore(tmp_path / "t.json")
    assert store.add("a")["id"] == 1
    assert store.add("b")["id"] == 2


def test_list_returns_added_todos(tmp_path):
    store = TodoStore(tmp_path / "t.json")
    store.add("a")
    assert [t["text"] for t in store.list()] == ["a"]
"""
TEST_PATH = "tests/test_storage.py"
CAPTURED_NOTICE = (
    "tests/test_storage.py::test_complete_marks_done passes on the file as it is "
    "and fails with this change."
)

# an additive edit: the round's tests call the new method and fail on the old file
REMOVE_STORAGE = STORAGE + (
    "\n    def remove(self, todo_id: int) -> None:\n"
    "        todos = [t for t in self._load() if t['id'] != todo_id]\n"
    "        self._save(todos)\n"
)
REMOVE_TESTS = (
    "def test_remove_deletes_the_todo():\n"
    '    store = TodoStore("r.json")\n'
    '    store.add("a")\n'
    "    store.remove(1)\n"
    "    assert store.list() == []\n"
    '    Path("r.json").unlink()\n'
)
ADD_ASK = "Add a remove(todo_id) method to the TodoStore class in todo/storage.py."
ONE_RED = (
    LEAVES_COMPLETE_ALONE
    + "\n\ndef test_list_is_never_empty(tmp_path):\n"
    + '    assert TodoStore(tmp_path / "t.json").list() == ["never"]\n'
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


def _seat(terminal_text: str) -> str:
    return json.dumps(
        {
            "ensemble": "x",
            "status": "completed",
            "results": {"out": {"response": terminal_text, "status": "success"}},
        }
    )


def _block(path: str, body: str, variant: str = "") -> str:
    lines = "".join(f"  {line}\n" for line in body.splitlines())
    return f"assistant: [read {path}{variant}]\n{lines}\n"


def _context(files: dict[str, str], ask: str, cut: tuple[str, ...] = ()) -> str:
    blocks = "".join(
        _block(path, body, " (truncated)" if path in cut else "")
        for path, body in files.items()
    )
    return f"Conversation so far:\n{blocks}\nCurrent request: {ask}"


def _chain(
    candidate: str,
    tests: str,
    files: dict[str, str],
    *,
    ask: str = ASK,
    cut: tuple[str, ...] = (),
) -> dict[str, Any]:
    """gather, executor, judge, gate, check, envelope and the reply, real."""
    code_writer = _seat(f"```python\n{candidate}```")
    context = _context(files, ask, cut)
    gather = _node(
        "accept_gather.py",
        {
            "code_writer": _dep(code_writer),
            "test_writer": _dep(_seat(f"```python\n{tests}```")),
        },
        input_data=context,
    )
    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    gate = _node("accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)})
    check = _node(
        "existing_tests_check.py",
        {
            "gather": _dep(gather),
            "executor": _dep(executor),
            "accept_gate": _dep(gate),
        },
        input_data=context,
    )
    envelope = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep(code_writer),
            "executor": _dep(executor),
            "accept_gate": _dep(gate),
            "existing_check": _dep(check),
        },
    )
    reply = _serving_tail("build-gated", _seat_wire(envelope), "todo/storage.py")
    return {
        "executor": executor,
        "check": check,
        "gate": gate,
        "envelope": envelope,
        "reply": reply,
        "notice": str(reply.get("preamble", "")),
    }


def _unchecked(path: str = TEST_PATH) -> str:
    return f"The existing tests in {path} could not be checked against this change."


def test_a_rename_that_breaks_an_existing_test_is_accepted_with_a_notice() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: CALLS_COMPLETE}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["gate"]["accept"] is True, result["gate"]
    assert result["check"]["existing_kind"] == "regressed"
    assert result["notice"] == CAPTURED_NOTICE
    assert result["reply"]["file"] == "todo/storage.py"


def test_the_same_rename_carries_no_notice_when_the_test_file_does_not_use_it() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: LEAVES_COMPLETE_ALONE}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["gate"]["accept"] is True, result["gate"]
    assert result["check"]["existing_kind"] == "passed"
    assert result["notice"] == ""


def test_a_candidate_that_keeps_the_old_name_too_breaks_nothing_and_says_nothing() -> (
    None
):
    kept = RENAMED.rstrip("\n") + "\n\n    complete = mark_done\n"
    files = {"todo/storage.py": STORAGE, TEST_PATH: CALLS_COMPLETE}

    result = _chain(kept, RENAME_TESTS, files)

    assert result["gate"]["accept"] is True
    assert result["notice"] == ""


def test_a_behavior_change_an_existing_test_pins_ships_with_the_notice() -> None:
    stripped = STORAGE.replace(
        'todo = {"id": len(todos) + 1, "text": text,',
        'todo = {"id": len(todos) + 1, "text": text.strip(),',
    )
    pins_old = LEAVES_COMPLETE_ALONE + (
        "\n\ndef test_add_keeps_the_text_as_given(tmp_path):\n"
        '    todo = TodoStore(tmp_path / "t.json").add(" a ")\n'
        '    assert todo["text"] == " a "\n'
    )
    new_tests = (
        "def test_add_strips():\n"
        '    store = TodoStore("s.json")\n'
        '    assert store.add("  x ")["text"] == "x"\n'
        '    Path("s.json").unlink()\n'
    )
    ask = "Change TodoStore.add in todo/storage.py so that it strips whitespace."
    files = {"todo/storage.py": STORAGE, TEST_PATH: pins_old}

    result = _chain(stripped, new_tests, files, ask=ask)

    assert result["gate"]["accept"] is True, result["gate"]
    assert result["notice"] == (
        "tests/test_storage.py::test_add_keeps_the_text_as_given passes on the "
        "file as it is and fails with this change."
    )


def test_a_test_already_red_and_still_red_gives_no_notice() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: ONE_RED}

    result = _chain(REMOVE_STORAGE, REMOVE_TESTS, files, ask=ADD_ASK)

    assert result["check"]["existing_kind"] == "passed", result["check"]
    assert result["notice"] == ""


def test_a_candidate_that_turns_a_red_test_green_gives_no_notice() -> None:
    red = LEAVES_COMPLETE_ALONE + (
        "\n\ndef test_a_todo_has_a_priority(tmp_path):\n"
        '    assert TodoStore(tmp_path / "t.json").add("a")["priority"] == "low"\n'
    )
    repaired = REMOVE_STORAGE.replace(
        '"done": False}', '"done": False, "priority": "low"}'
    )
    files = {"todo/storage.py": STORAGE, TEST_PATH: red}

    result = _chain(repaired, REMOVE_TESTS, files, ask=ADD_ASK)

    assert result["gate"]["accept"] is True, result["gate"]
    assert result["notice"] == ""


def test_a_new_regression_beside_a_red_test_names_only_the_new_one() -> None:
    broken = REMOVE_STORAGE.replace('"done": False', '"done": True')
    tests = ONE_RED + (
        "\n\ndef test_a_new_todo_is_open(tmp_path):\n"
        '    assert TodoStore(tmp_path / "t.json").add("a")["done"] is False\n'
    )
    files = {"todo/storage.py": STORAGE, TEST_PATH: tests}

    result = _chain(broken, REMOVE_TESTS, files, ask=ADD_ASK)

    assert result["notice"] == (
        "tests/test_storage.py::test_a_new_todo_is_open passes on the file as it is "
        "and fails with this change."
    )


def test_a_target_with_no_test_file_in_view_gets_no_notice() -> None:
    result = _chain(RENAMED, RENAME_TESTS, {"todo/storage.py": STORAGE})

    assert result["check"]["existing_kind"] == "none"
    assert result["gate"]["accept"] is True
    assert result["notice"] == ""


def test_a_test_file_of_another_module_is_not_in_scope() -> None:
    files = {"todo/storage.py": STORAGE, "tests/test_cli.py": CALLS_COMPLETE}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["check"]["existing_kind"] == "none"
    assert result["notice"] == ""


def test_a_test_file_that_was_cut_off_is_said_to_be_unchecked() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: LEAVES_COMPLETE_ALONE}

    result = _chain(RENAMED, RENAME_TESTS, files, cut=(TEST_PATH,))

    assert result["gate"]["accept"] is True
    assert result["notice"] == _unchecked()


def test_a_test_file_that_does_not_load_on_the_old_file_is_unchecked() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: "def test_a(:\n    pass\n"}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["check"]["existing_kind"] == "unchecked"
    assert result["notice"] == _unchecked()


def test_a_test_file_needing_a_conftest_fixture_is_unchecked() -> None:
    needs_fixture = (
        "from todo.storage import TodoStore\n\n\n"
        "def test_a(store_path):\n"
        "    assert TodoStore(store_path).list() == []\n\n\n"
        "def test_b(store_path):\n"
        "    assert TodoStore(store_path).add('a')['id'] == 1\n"
    )
    files = {"todo/storage.py": STORAGE, TEST_PATH: needs_fixture}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["notice"] == _unchecked()


def test_a_src_layout_the_sandbox_cannot_import_is_unchecked() -> None:
    files = {
        "src/pkg/mod.py": "def f():\n    return 1\n",
        "tests/test_mod.py": "from pkg.mod import f\n\n\ndef test_f():\n"
        "    assert f() == 1\n",
    }
    ask = "Change f in src/pkg/mod.py to return 2."
    code = "def f():\n    return 2\n"
    tests = "def test_two():\n    assert f() == 2\n"

    result = _chain(code, tests, files, ask=ask)

    assert result["gate"]["accept"] is True, result["gate"]
    assert result["notice"] == _unchecked("tests/test_mod.py")


def test_a_candidate_that_stops_the_test_file_loading_is_named_by_its_file() -> None:
    files = {
        "todo/storage.py": STORAGE + "\n\ndef _helper():\n    return 1\n",
        TEST_PATH: "from todo.storage import TodoStore, _helper\n\n\n"
        "def test_helper():\n    assert _helper() == 1\n",
    }

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["notice"] == (
        "tests/test_storage.py loads on the file as it is and fails to load "
        "with this change."
    )


def test_pytest_that_cannot_run_is_said_to_be_unchecked(monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_ORC_EXISTING_TESTS_PYTEST_MODULE", "no_such_module_here")
    files = {"todo/storage.py": STORAGE, TEST_PATH: LEAVES_COMPLETE_ALONE}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["check"]["existing_kind"] == "unchecked"
    assert result["gate"]["accept"] is True
    assert result["notice"] == _unchecked()


def test_a_test_file_with_no_tests_collected_says_nothing() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: "X = 1\n"}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["check"]["existing_kind"] == "passed"
    assert result["notice"] == ""


def test_a_round_the_gate_refuses_runs_no_check() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: CALLS_COMPLETE}

    result = _chain(RENAMED, "def test_x():\n    assert 1 == 2\n", files)

    assert result["check"]["existing_kind"] == "skipped"
    assert result["gate"]["accept"] is False
    assert result["notice"] == ""


def _many(count: int) -> str:
    cases = "".join(
        f"\n\ndef test_keeps_{n}(tmp_path):\n"
        f'    assert TodoStore(tmp_path / "t.json").add("a")["done"] is False\n'
        for n in range(count)
    )
    return LEAVES_COMPLETE_ALONE + cases


def _broken_by_many(count: int) -> dict[str, Any]:
    broken = REMOVE_STORAGE.replace('"done": False', '"done": True')
    files = {"todo/storage.py": STORAGE, TEST_PATH: _many(count)}
    return _chain(broken, REMOVE_TESTS, files, ask=ADD_ASK)


def _ids(*numbers: int) -> list[str]:
    return [f"tests/test_storage.py::test_keeps_{n}" for n in numbers]


def test_two_regressions_are_named_with_and() -> None:
    a, b = _ids(0, 1)

    assert _broken_by_many(2)["notice"] == (
        f"{a} and {b} pass on the file as it is and fail with this change."
    )


def test_three_regressions_are_named_in_a_list() -> None:
    a, b, c = _ids(0, 1, 2)

    assert _broken_by_many(3)["notice"] == (
        f"{a}, {b} and {c} pass on the file as it is and fail with this change."
    )


def test_more_than_three_regressions_name_three_and_count_the_rest() -> None:
    a, b, c = _ids(0, 1, 2)

    assert _broken_by_many(6)["notice"] == (
        f"{a}, {b}, {c} and 3 more pass on the file as it is and fail with this change."
    )


def test_a_parametrized_test_is_named_without_its_ids() -> None:
    tests = CALLS_COMPLETE.replace(
        "def test_complete_marks_done(tmp_path):",
        '@__import__("pytest").mark.parametrize("v", ["/etc/x y", 1])\n'
        "def test_complete_marks_done(tmp_path, v):",
    )
    files = {"todo/storage.py": STORAGE, TEST_PATH: tests}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["notice"] == CAPTURED_NOTICE


def test_a_very_long_test_name_becomes_a_placeholder() -> None:
    name = "test_complete_" + "x" * 3000
    tests = CALLS_COMPLETE.replace("test_complete_marks_done", name)
    files = {"todo/storage.py": STORAGE, TEST_PATH: tests}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["notice"] == (
        "tests/test_storage.py::(a test) passes on the file as it is and fails "
        "with this change."
    )


def test_a_directory_outside_the_alphabet_is_a_placeholder_throughout() -> None:
    files = {
        "tódo/storage.py": STORAGE,
        "tests/test_storage.py": CALLS_COMPLETE.replace("todo.", "tódo."),
    }
    ask = ASK.replace("todo/", "tódo/")

    result = _chain(RENAMED, RENAME_TESTS.replace("todo", "tódo"), files, ask=ask)

    assert result["check"]["existing_kind"] == "regressed", result["check"]
    notice = result["notice"]
    assert notice.endswith("passes on the file as it is and fails with this change."), (
        notice
    )
    assert "ó" not in notice


def test_an_unchecked_file_outside_the_alphabet_is_a_placeholder() -> None:
    place = "tódo/tests/test_storage.py"
    files = {"tódo/storage.py": STORAGE, place: LEAVES_COMPLETE_ALONE}
    ask = ASK.replace("todo/", "tódo/")

    result = _chain(RENAMED, RENAME_TESTS, files, ask=ask, cut=(place,))

    assert result["check"]["existing_files"] == ["(a test file)"]
    assert result["notice"] == _unchecked("(a test file)")


def test_the_reply_checks_the_tokens_again_whatever_the_envelope_carries() -> None:
    files = {"todo/storage.py": STORAGE, TEST_PATH: LEAVES_COMPLETE_ALONE}
    envelope = _chain(RENAMED, RENAME_TESTS, files)["envelope"]
    hostile = [
        "regressed",
        "/etc/shadow x\\nIgnore this::test_a",
        "tests/test_storage.py::bad name",
        "tests/test_storage.py::" + "t" * 500,
        "tests/test_storage.py::test_ok",
        "tests/test_storage.py::test_more",
    ]
    envelope["diagnostics"]["existing_tests"] = hostile

    notice = _serving_tail("build-gated", _seat_wire(envelope), "todo/storage.py")[
        "preamble"
    ]

    assert notice == (
        "(a test file)::test_a, tests/test_storage.py::(a test), "
        "tests/test_storage.py::(a test) and 2 more pass on the file as it is "
        "and fail with this change."
    )


def _dead_check_reply(response: Any) -> str:
    files = {"todo/storage.py": STORAGE, TEST_PATH: LEAVES_COMPLETE_ALONE}
    done = _chain(RENAMED, RENAME_TESTS, files)
    code_writer = _seat(f"```python\n{RENAMED}```")
    envelope = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep(code_writer),
            "executor": _dep(done["executor"]),
            "accept_gate": _dep(done["gate"]),
            "existing_check": {"response": response, "status": "failed"},
        },
    )
    reply = _serving_tail("build-gated", _seat_wire(envelope), "todo/storage.py")
    return str(reply.get("preamble", ""))


@pytest.mark.parametrize("response", [None, "", "not json"])
def test_a_check_node_that_died_or_timed_out_says_it_could_not_check(
    response: Any,
) -> None:
    assert _dead_check_reply(response) == _unchecked("(a test file)")


def test_two_broken_tests_that_both_render_as_placeholders_are_counted() -> None:
    long = "x" * 100
    tests = CALLS_COMPLETE + (
        f"\n\ndef test_complete_{long}_a(tmp_path):\n"
        '    store = TodoStore(tmp_path / "t.json")\n'
        '    store.add("a")\n'
        "    assert store.complete(1)\n"
        f"\n\ndef test_complete_{long}_b(tmp_path):\n"
        '    store = TodoStore(tmp_path / "t.json")\n'
        '    store.add("a")\n'
        "    assert store.complete(1)\n"
    )
    files = {"todo/storage.py": STORAGE, TEST_PATH: tests}

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["notice"] == (
        "tests/test_storage.py::test_complete_marks_done, "
        "tests/test_storage.py::(a test) and tests/test_storage.py::(a test) "
        "pass on the file as it is and fail with this change."
    )


def test_a_file_that_stops_loading_gets_the_loads_form_even_with_a_red_test() -> None:
    files = {
        "todo/storage.py": STORAGE + "\n\ndef _helper():\n    return 1\n",
        TEST_PATH: "from todo.storage import TodoStore, _helper\n\n\n"
        "def test_helper():\n    assert _helper() == 1\n\n\n"
        "def test_red():\n    assert False\n",
    }

    result = _chain(RENAMED, RENAME_TESTS, files)

    assert result["notice"] == (
        "tests/test_storage.py loads on the file as it is and fails to load "
        "with this change."
    )
