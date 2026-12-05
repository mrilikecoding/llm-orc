"""An edit reads the target's own test file where the listing shows it.

The gate runs an existing test file against the candidate only when the file
is in the conversation (``existing_tests_check.py``). Every edit of an
existing ``.py`` file that is not a tests-only ask therefore needs two
things from the client when the target's test file is not yet in view: a
listing (one glob, when no listing is in view) and, when the listing shows
exactly one test file in a place the existing-tests rule accepts, one read of
it. Decisions are driven through ``classify`` as a subprocess, the way the
engine runs it.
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

TARGET = "todo/storage.py"
ASK = (
    "Rename TodoStore.complete in todo/storage.py to mark_done and update every "
    "caller, including the tests."
)
STDLIB_READ = (
    f"assistant: [read {TARGET}]\n  import json\n\n  class TodoStore:\n      pass\n"
)
TEST_READ = "assistant: [read tests/test_storage.py]\n  def test_a():\n      pass\n"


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


def _listing(*paths: str, extra: int = 0) -> str:
    raw = "\n".join(f"/w/{p}" for p in paths)
    raw += "".join(f"\n/w/pad/m{i}.py" for i in range(extra))
    return _render_glob_block("**/*py*", raw)


def _turn(*paths: str, tail: str = "") -> str:
    return "\n".join([_listing("setup.py", TARGET, *paths), STDLIB_READ, tail])


def test_an_edit_of_a_stdlib_only_target_with_no_listing_asks_for_one() -> None:
    decision = _classify(ASK, STDLIB_READ)

    assert decision["needs_glob"] == "py"
    assert not decision.get("needs_files")


def test_the_listed_test_file_is_then_read() -> None:
    decision = _classify(ASK, _turn("tests/test_storage.py"))

    assert not decision.get("needs_glob")
    assert decision["needs_files"] == ["tests/test_storage.py"]


def test_a_listing_with_no_test_file_asks_for_nothing_more() -> None:
    decision = _classify(ASK, _turn("todo/__init__.py"))

    assert not decision.get("needs_glob")
    assert not decision.get("needs_files")


def test_two_test_files_in_accepted_places_read_neither() -> None:
    decision = _classify(ASK, _turn("tests/test_storage.py", "todo/test_storage.py"))

    assert not decision.get("needs_files")


def test_a_test_file_of_another_module_is_not_read() -> None:
    decision = _classify(ASK, _turn("tests/test_cli.py", "other/test_storage.py"))

    assert not decision.get("needs_files")


def test_a_cut_listing_reads_no_test_file_and_asks_for_no_second_listing() -> None:
    context = "\n".join(
        [_listing(TARGET, "tests/test_storage.py", extra=60), STDLIB_READ]
    )

    decision = _classify(ASK, context)

    assert "(truncated)" in context
    assert not decision.get("needs_glob")
    assert not decision.get("needs_files")


def test_a_failed_read_of_the_listed_test_file_is_not_asked_again() -> None:
    failed = "assistant: [read tests/test_storage.py (failed)] File not found"

    decision = _classify(ASK, _turn("tests/test_storage.py", tail=failed))

    assert not decision.get("needs_files")


def test_the_test_file_read_this_turn_is_not_read_again() -> None:
    context = _turn("tests/test_storage.py", tail=TEST_READ)

    assert not _classify(ASK, context, [TARGET, "tests/test_storage.py"]).get(
        "needs_files"
    )


def test_the_test_file_read_in_an_earlier_turn_is_read_again() -> None:
    context = _turn("tests/test_storage.py", tail=TEST_READ)

    assert _classify(ASK, context, [TARGET])["needs_files"] == ["tests/test_storage.py"]


def test_a_target_not_yet_read_is_read_first_and_no_listing_is_asked() -> None:
    decision = _classify(ASK)

    assert decision["needs_files"] == [TARGET]
    assert not decision.get("needs_glob")


@pytest.mark.parametrize(
    "ask",
    [
        "Write tests for todo/storage.py",
        "Explain todo/storage.py",
    ],
)
def test_a_turn_that_is_not_an_edit_reads_no_test_file(ask: str) -> None:
    decision = _classify(ask, _turn("tests/test_storage.py"))

    assert "tests/test_storage.py" not in decision.get("needs_files", [])


def test_a_tests_only_ask_asks_for_no_listing_for_the_gate() -> None:
    decision = _classify("Write tests for todo/storage.py", STDLIB_READ)

    assert not decision.get("needs_glob")


def test_a_test_file_already_in_view_beside_the_target_asks_for_no_listing() -> None:
    read = "assistant: [read todo/test_storage.py]\n  def test_a():\n      pass\n"

    decision = _classify(ASK, "\n".join([STDLIB_READ, read]))

    assert not decision.get("needs_glob")


@pytest.mark.parametrize(
    "ask",
    [
        "Add a remove method to todo/storage.py",
        "In todo/storage.py, extract the lookup loop into a private helper.",
    ],
)
def test_an_edit_that_is_not_led_by_a_fix_verb_reads_the_listed_test_file(
    ask: str,
) -> None:
    decision = _classify(ask, _turn("tests/test_storage.py"))

    assert "tests/test_storage.py" in decision.get("needs_files", [])


def test_a_fix_led_turn_asks_for_no_listing_of_its_own() -> None:
    decision = _classify(
        "Fix the bug in todo/storage.py: save drops items.", STDLIB_READ
    )

    assert not decision.get("needs_glob")
    assert decision["needs_files"] == ["test_storage.py"]
