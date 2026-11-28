"""Routing of an ask that builds code AND names the test file to write
(#123, design point 1).

"In todo/storage.py, add remove(). Add tests for it in tests/test_storage.py."
is a build with a tests companion: it routes to the code seat (after the
build's own discovery) and the decision carries the test file the ask named,
directory kept, as ``tests_file``. Every other ask routes exactly as before,
and carries no ``tests_file`` key at all.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llm_orc.web.serving.serving_ensemble_caller import _render_glob_block

REPO = Path(__file__).resolve().parents[3]
CLASSIFY = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "classify.py"

PROBE_1 = (
    "In todo/storage.py, add a remove(todo_id) method to TodoStore that "
    "deletes the todo with that id and raises KeyError if there is no such "
    "todo. Add tests for it in tests/test_storage.py."
)
_SOURCE_READ = "assistant: [read todo/storage.py]\n  class TodoStore:\n      pass\n"


def _classify(
    task: str, context: str = "", read_paths: list[str] | None = None
) -> dict[str, Any]:
    turn = {"task": task, "context": context, "read_paths": read_paths or []}
    out = subprocess.run(
        [sys.executable, str(CLASSIFY)],
        input=json.dumps({"input": json.dumps(turn)}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_the_probe_ask_is_not_tests_primary_and_carries_the_tests_file() -> None:
    decision = _classify(PROBE_1)

    assert decision["target"] == "need-glob"
    assert decision["file"] == "todo/storage.py"
    assert decision["tests_file"] == "tests/test_storage.py"


def _listing(*paths: str, extra: int = 0) -> str:
    raw = "\n".join(f"/w/{p}" for p in paths)
    raw += "".join(f"\n/w/pad/m{i}.py" for i in range(extra))
    return _render_glob_block("**/*py*", raw)


_TEST_READ = (
    "assistant: [read tests/test_storage.py]\n  def test_old():\n      assert True\n"
)
_BOTH = "todo/storage.py", "tests/test_storage.py"


def test_the_listing_showing_the_test_file_reads_it_beside_the_source() -> None:
    decision = _classify(PROBE_1, _listing(*_BOTH))

    assert decision["target"] == "need-files"
    assert decision["needs_files"] == ["todo/storage.py", "tests/test_storage.py"]
    assert decision["tests_file"] == "tests/test_storage.py"


def test_the_source_already_read_leaves_only_the_test_file_to_request() -> None:
    decision = _classify(PROBE_1, _listing(*_BOTH) + "\n" + _SOURCE_READ)

    assert decision["needs_files"] == ["tests/test_storage.py"]


def test_both_files_read_reaches_the_code_seat() -> None:
    context = "\n".join([_listing(*_BOTH), _SOURCE_READ, _TEST_READ])

    decision = _classify(PROBE_1, context, list(_BOTH))

    assert decision["target"] == "code-seat"
    assert decision["tests_file"] == "tests/test_storage.py"


def test_a_complete_listing_without_the_test_file_makes_it_a_new_file() -> None:
    context = "\n".join([_listing("todo/storage.py", "todo/cli.py"), _SOURCE_READ])

    decision = _classify(PROBE_1, context)

    assert decision["target"] == "code-seat"
    assert decision["tests_file"] == "tests/test_storage.py"


def test_a_truncated_listing_refuses_the_whole_turn() -> None:
    decision = _classify(PROBE_1, _listing(*_BOTH, extra=60) + "\n" + _SOURCE_READ)

    assert decision["build"] is False
    assert decision["needs_files"] == []
    assert "tests/test_storage.py" in decision["read_failed"]
    assert "listing" in decision["read_failed"]


def test_a_truncated_read_of_the_test_file_refuses_the_whole_turn() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH),
            _SOURCE_READ,
            "assistant: [read tests/test_storage.py (truncated)]\n  def test_old():",
        ]
    )

    decision = _classify(PROBE_1, context, list(_BOTH))

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_a_failed_read_of_a_listed_test_file_refuses_the_whole_turn() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH),
            _SOURCE_READ,
            "assistant: [read tests/test_storage.py (failed)] permission denied",
        ]
    )

    decision = _classify(PROBE_1, context, list(_BOTH))

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_a_modify_verb_ask_still_lists_before_it_reads() -> None:
    task = (
        "In todo/storage.py, modify TodoStore to add remove(todo_id). "
        "Add tests for it in tests/test_storage.py."
    )

    decision = _classify(task)

    assert decision["target"] == "need-glob"
    assert decision["tests_file"] == "tests/test_storage.py"


def test_a_read_source_without_a_listing_still_asks_for_the_listing() -> None:
    decision = _classify(PROBE_1, _SOURCE_READ)

    assert decision["target"] == "need-glob"
    assert decision["build"] is False


# What each ask routed to before the companion existed: (target, file).
_AS_BEFORE = [
    ("write tests for todo.py", "need-files", "todo.py"),
    ("add tests for it", "tests-seat", "test_solution.py"),
    ("implement X with tests", "need-glob", "solution.py"),
    ("Create test_utils.py with tests for utils.py", "need-files", "test_utils.py"),
    ("Create test_utils.py with tests for the helpers", "tests-seat", "test_utils.py"),
    (
        "Add tests in tests/test_storage.py for remove in todo/storage.py",
        "need-files",
        "tests/test_storage.py",
    ),
    (
        "Add tests for todo/storage.py in tests/test_storage.py",
        "need-files",
        "todo/storage.py",
    ),
    ("Write tests in tests/test_storage.py", "tests-seat", "tests/test_storage.py"),
    (
        "For todo/storage.py: tests for remove in tests/test_storage.py.",
        "need-files",
        "todo/storage.py",
    ),
    (
        "Implement caching, then add tests for todo/storage.py "
        "in tests/test_storage.py.",
        "need-files",
        "todo/storage.py",
    ),
    (
        "Write test_utils.py using utils. Add tests in tests/test_utils.py.",
        "tests-seat",
        "test_utils.py",
    ),
    (
        "In todo/storage.py, add remove(). Add tests for it.",
        "need-files",
        "todo/storage.py",
    ),
]


@pytest.mark.parametrize(("task", "target", "file"), _AS_BEFORE)
def test_asks_without_a_build_clause_then_a_named_test_file_route_as_before(
    task: str, target: str, file: str
) -> None:
    decision = _classify(task)

    assert "tests_file" not in decision
    assert (decision["target"], decision["file"]) == (target, file)


def test_a_tests_only_ask_still_goes_to_the_tests_seat() -> None:
    decision = _classify("Write tests in tests/test_storage.py")

    assert decision["target"] == "tests-seat"
    assert decision["file"] == "tests/test_storage.py"


def test_a_fix_led_ask_is_left_to_the_fix_chain() -> None:
    task = (
        "Fix todo/storage.py so remove raises KeyError and "
        "add tests in tests/test_storage.py."
    )

    decision = _classify(task)

    assert "tests_file" not in decision
    assert decision["target"] == "need-files"
    assert decision["needs_files"] == ["todo/storage.py"]


def test_a_code_only_ask_is_unchanged() -> None:
    decision = _classify("In todo/storage.py, add a remove(todo_id) method.")

    assert "tests_file" not in decision
    assert decision["target"] == "need-glob"


def test_resolve_passes_the_tests_file_on_and_only_when_classify_set_it() -> None:
    resolve = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "resolve.py"

    def run(classified: dict[str, Any]) -> dict[str, Any]:
        out = subprocess.run(
            [sys.executable, str(resolve)],
            input=json.dumps(
                {"dependencies": {"classify": {"response": json.dumps(classified)}}}
            ),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        result: dict[str, Any] = json.loads(out)
        return result

    base = {"target": "code-seat", "kind": "python_module", "build": True}

    assert run({**base, "tests_file": "tests/test_a.py"})["tests_file"] == (
        "tests/test_a.py"
    )
    assert "tests_file" not in run(base)


def test_an_unusable_listing_refuses_the_whole_turn() -> None:
    context = "\n".join(
        [
            "assistant: [globbed ? (failed)] pattern echo did not match",
            _SOURCE_READ,
        ]
    )

    decision = _classify(PROBE_1, context)

    assert decision["build"] is False
    assert "listing" in decision["read_failed"]


def test_an_empty_listing_is_a_complete_one_and_the_test_file_is_new() -> None:
    context = "\n".join(["assistant: [globbed py (failed)] empty glob result"])

    decision = _classify(PROBE_1, context)

    assert decision["target"] == "code-seat"


_TAIL = "Add tests for it in "


@pytest.mark.parametrize(
    "task",
    [
        "Create README.md. Add tests for it in tests/test_readme.py.",
        "Write a hello.js and add tests for it in tests/test_hello.py.",
        "In todo/storage.py add remove(). "
        + _TAIL
        + "tests/test_a.py and tests/test_b.py.",
        "In todo/storage.py and todo/cli.py add remove(). "
        + _TAIL
        + "tests/test_a.py.",
        "In todo/storage.py add remove(). " + _TAIL + "/etc/test_x.py.",
        "In todo/storage.py add remove(). " + _TAIL + "~/test_x.py.",
        "In todo/storage.py add remove(). " + _TAIL + "tests\\test_x.py.",
        "In todo/storage.py add remove(). " + _TAIL + "C:/w/tests/test_x.py.",
        "In todo/storage.py add remove(). " + _TAIL + "../tests/test_x.py.",
    ],
    ids=[
        "readme",
        "js",
        "two-test-files",
        "two-sources",
        "absolute",
        "tilde",
        "backslash",
        "drive",
        "parent",
    ],
)
def test_asks_that_are_out_of_scope_do_not_become_companion_turns(task: str) -> None:
    assert "tests_file" not in _classify(task)


def test_a_dot_slash_test_path_is_still_a_relative_path() -> None:
    task = "In todo/storage.py add remove(). " + _TAIL + "./tests/test_x.py."

    assert _classify(task)["tests_file"] == "tests/test_x.py"


@pytest.mark.parametrize(
    "task",
    [
        "In todo/storage.py add remove(). Do not add tests for it in tests/test_a.py.",
        "In todo/storage.py add remove(). Don't add tests for it in tests/test_a.py.",
        "In todo/storage.py add remove(), without writing tests for it "
        "in tests/test_a.py.",
    ],
)
def test_a_negated_tests_clause_does_not_fire(task: str) -> None:
    assert "tests_file" not in _classify(task)


def test_a_no_in_an_earlier_sentence_does_not_stop_the_companion() -> None:
    assert "tests_file" in _classify(PROBE_1)


def test_an_explain_turn_never_carries_the_tests_file() -> None:
    task = (
        "What does todo/storage.py do when I add remove? "
        "Add tests for it in tests/test_storage.py."
    )

    decision = _classify(task)

    assert decision["target"] in ("not-grounded", "explainer", "need-files")
    assert "tests_file" not in decision


_OTHER_READ = (
    "assistant: [read other/test_storage.py]\n  def test_other():\n      pass\n"
)


def test_a_same_named_test_file_elsewhere_is_not_a_view_of_the_named_one() -> None:
    context = "\n".join(
        [_listing(*_BOTH, "other/test_storage.py"), _SOURCE_READ, _OTHER_READ]
    )

    decision = _classify(PROBE_1, context, ["todo/storage.py"])

    assert decision["needs_files"] == ["tests/test_storage.py"]


def test_a_failed_read_of_a_same_named_file_elsewhere_does_not_refuse() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH, "other/test_storage.py"),
            _SOURCE_READ,
            "assistant: [read other/test_storage.py (failed)] permission denied",
        ]
    )

    decision = _classify(PROBE_1, context, ["todo/storage.py"])

    assert decision["needs_files"] == ["tests/test_storage.py"]


def test_a_read_from_an_earlier_turn_is_asked_for_again() -> None:
    context = "\n".join([_listing(*_BOTH), _SOURCE_READ, _TEST_READ])

    decision = _classify(PROBE_1, context, ["todo/storage.py"])

    assert decision["target"] == "need-files"
    assert decision["needs_files"] == ["tests/test_storage.py"]


def test_an_absolute_client_path_still_counts_as_the_named_file() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH),
            _SOURCE_READ,
            "assistant: [read /w/tests/test_storage.py]\n  def test_old(): pass\n",
        ]
    )

    decision = _classify(PROBE_1, context, list(_BOTH))

    assert decision["target"] == "code-seat"


def test_an_earlier_view_of_a_file_the_listing_no_longer_shows_refuses() -> None:
    context = "\n".join([_listing("todo/storage.py"), _SOURCE_READ, _TEST_READ])

    decision = _classify(PROBE_1, context, ["todo/storage.py"])

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_this_turns_read_of_a_same_named_file_elsewhere_hides_nothing() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH, "other/test_storage.py"),
            _SOURCE_READ,
            _OTHER_READ,
            "assistant: [read tests/test_storage.py (truncated)] client read cap",
        ]
    )

    decision = _classify(PROBE_1, context, [*_BOTH, "other/test_storage.py"])

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]

    ok = "\n".join(
        [
            _listing(*_BOTH, "other/test_storage.py"),
            _SOURCE_READ,
            _OTHER_READ,
            _TEST_READ,
        ]
    )
    both = _classify(PROBE_1, ok, [*_BOTH, "other/test_storage.py"])
    assert both["target"] == "code-seat"


def test_two_views_of_the_named_path_are_not_one_whole_read() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH),
            _SOURCE_READ,
            "assistant: [read /a/tests/test_storage.py]\n  def test_a(): pass\n",
            "assistant: [read /b/tests/test_storage.py]\n  def test_b(): pass\n",
        ]
    )

    decision = _classify(PROBE_1, context, list(_BOTH))

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_a_listing_entry_differing_only_in_case_settles_nothing() -> None:
    context = "\n".join([_listing("todo/storage.py", "Tests/Test_Storage.py")])

    decision = _classify(PROBE_1, context, ["todo/storage.py"])

    assert decision["build"] is False
    assert "does not settle" in decision["read_failed"]


def test_the_same_source_named_twice_is_still_one_source() -> None:
    task = (
        "In todo/storage.py, add remove() to TodoStore in todo/storage.py. "
        "Add tests for it in tests/test_storage.py."
    )

    assert _classify(task)["tests_file"] == "tests/test_storage.py"


def test_a_read_of_a_vendored_copy_is_not_a_view_of_the_named_file() -> None:
    vendored = "/w/vendor/pkg/tests/test_storage.py"
    context = "\n".join(
        [
            _listing(*_BOTH, "vendor/pkg/tests/test_storage.py"),
            _SOURCE_READ,
            f"assistant: [read {vendored}]\n  def test_v(): pass\n",
        ]
    )

    decision = _classify(PROBE_1, context, [*_BOTH, vendored])

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_an_absolute_read_with_no_resolvable_root_is_not_a_view() -> None:
    context = "\n".join(
        [
            _listing("tests/test_storage.py"),
            _SOURCE_READ,
            "assistant: [read /w/tests/test_storage.py]\n  def test_old(): pass\n",
        ]
    )

    decision = _classify(
        PROBE_1, context, ["todo/storage.py", "/w/tests/test_storage.py"]
    )

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_a_failed_fresh_read_leaves_no_view_even_beside_an_earlier_write() -> None:
    context = "\n".join(
        [
            _listing(*_BOTH),
            _SOURCE_READ,
            "assistant: [wrote tests/test_storage.py]\n  def test_old(): pass\n",
        ]
    )

    decision = _classify(PROBE_1, context, list(_BOTH))

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]


def test_a_truncated_listing_names_no_root_for_matching_an_absolute_read() -> None:
    sample = _render_glob_block(
        "**/*py*", "\n".join(f"/w/v/f{i}.py" for i in range(60))
    )
    nested = "/w/v/tests/test_storage.py"
    context = "\n".join(
        [sample, _SOURCE_READ, f"assistant: [read {nested}]\n  def test_v(): pass\n"]
    )

    decision = _classify(PROBE_1, context, ["todo/storage.py", nested])

    assert decision["build"] is False
    assert "tests/test_storage.py" in decision["read_failed"]
