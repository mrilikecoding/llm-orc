"""A fix-led turn reads the target's test file where the listing shows it (#182).

Rung 1.5 asks for a bare ``test_<stem>.py``. When a complete workspace
listing is in view and shows exactly one ``test_<stem>.py`` in a place the
existing-tests rule accepts, that path is read instead. Decisions are driven
through ``classify`` as a subprocess, the way the engine runs it.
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
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
CLASSIFY = SCRIPTS / "classify.py"

ASK = "Fix the bug in todo/storage.py: save drops the last item."
TARGET = "todo/storage.py"
TARGET_READ = f"assistant: [read {TARGET}]\n  class TodoStore:\n      pass\n"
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


def _listing(*paths: str, root: str = "/w", extra: int = 0) -> str:
    raw = "\n".join(f"{root}/{p}" for p in paths)
    raw += "".join(f"\n{root}/pad/m{i}.py" for i in range(extra))
    return _render_glob_block("**/*py*", raw)


def _reads(task: str, context: str, read_paths: list[str] | None = None) -> list[str]:
    reads: list[str] = _classify(task, context, read_paths).get("needs_files", [])
    return reads


def _fix_turn(*paths: str, extra_context: str = "") -> str:
    return "\n".join([_listing("setup.py", TARGET, *paths), TARGET_READ, extra_context])


@pytest.mark.parametrize(
    "place",
    [
        "todo/test_storage.py",
        "todo/tests/test_storage.py",
        "tests/test_storage.py",
        "tests/todo/test_storage.py",
    ],
)
def test_each_accepted_place_is_read_by_its_listed_path(place: str) -> None:
    assert _reads(ASK, _fix_turn(place)) == [place]


@pytest.mark.parametrize(
    "place",
    [
        "other/test_storage.py",
        "tests/other/test_storage.py",
        "todo/sub/test_storage.py",
    ],
)
def test_a_test_file_outside_the_accepted_places_is_not_read_by_this_rule(
    place: str,
) -> None:
    assert _reads(ASK, _fix_turn(place)) == ["test_storage.py"]


def test_two_matches_in_accepted_places_take_the_bare_read() -> None:
    context = _fix_turn("tests/test_storage.py", "todo/test_storage.py")

    assert _reads(ASK, context) == ["test_storage.py"]


def test_no_match_in_the_listing_takes_the_bare_read() -> None:
    assert _reads(ASK, _fix_turn("todo/__init__.py")) == ["test_storage.py"]


def test_no_listing_takes_the_bare_read_and_asks_for_none() -> None:
    decision = _classify(ASK, TARGET_READ)

    assert decision["needs_files"] == ["test_storage.py"]
    assert not decision.get("needs_glob")


def test_a_truncated_listing_takes_the_bare_read() -> None:
    context = "\n".join(
        [_listing(TARGET, "tests/test_storage.py", extra=60), TARGET_READ]
    )

    assert "(truncated)" in context
    assert _reads(ASK, context) == ["test_storage.py"]


def test_an_unusable_listing_takes_the_bare_read() -> None:
    context = "\n".join(
        ["assistant: [globbed ** (failed)] pattern echo did not match", TARGET_READ]
    )

    assert _reads(ASK, context) == ["test_storage.py"]


def test_the_listed_path_is_read_once_after_a_failed_bare_read() -> None:
    failed = "assistant: [read test_storage.py (failed)] File not found"
    context = _fix_turn("tests/test_storage.py", extra_context=failed)

    assert _reads(ASK, context) == ["tests/test_storage.py"]


def test_a_failed_read_of_the_listed_path_is_not_asked_again() -> None:
    failed = "assistant: [read tests/test_storage.py (failed)] File not found"
    context = _fix_turn("tests/test_storage.py", extra_context=failed)

    assert _reads(ASK, context) == []


def test_the_listed_file_read_this_turn_is_not_read_again() -> None:
    context = _fix_turn("tests/test_storage.py", extra_context=TEST_READ)

    assert _reads(ASK, context, ["tests/test_storage.py"]) == []


def test_the_listed_file_read_in_an_earlier_turn_is_read_again() -> None:
    context = _fix_turn("tests/test_storage.py", extra_context=TEST_READ)

    assert _reads(ASK, context, [TARGET]) == ["tests/test_storage.py"]


def test_the_absolute_spelling_of_a_read_counts_as_this_turns_read() -> None:
    read = "assistant: [read /w/tests/test_storage.py]\n  def test_a():\n      pass\n"
    context = _fix_turn("tests/test_storage.py", extra_context=read)

    assert _reads(ASK, context, ["/w/tests/test_storage.py"]) == []


FLAT_ASK = "fix the bug in buggy.py"
FLAT_READ = "assistant: [read buggy.py]\n  def scale():\n      pass\n"


@pytest.mark.parametrize(
    "listing",
    [None, ["buggy.py", "test_buggy.py"], ["buggy.py", "tests/test_buggy.py"]],
    ids=["no-listing", "flat-listing", "only-tests-dir"],
)
def test_a_flat_layout_keeps_the_bare_read_unless_only_tests_dir_has_it(
    listing: list[str] | None,
) -> None:
    parts = [FLAT_READ] if listing is None else [_listing(*listing), FLAT_READ]
    reads = _reads(FLAT_ASK, "\n".join(parts))

    if listing == ["buggy.py", "tests/test_buggy.py"]:
        assert reads == ["tests/test_buggy.py"]
    else:
        assert reads == ["test_buggy.py"]


def test_a_flat_test_beside_a_tests_dir_copy_is_two_matches_and_stays_bare() -> None:
    listing = ["buggy.py", "test_buggy.py", "tests/test_buggy.py"]

    assert _reads(FLAT_ASK, "\n".join([_listing(*listing), FLAT_READ])) == [
        "test_buggy.py"
    ]


@pytest.mark.parametrize(
    "ask",
    [
        "Write tests for todo/storage.py",
        "Add a remove method to todo/storage.py",
        "Explain todo/storage.py",
    ],
)
def test_a_turn_that_is_not_fix_led_reads_no_test_file(ask: str) -> None:
    context = _fix_turn("tests/test_storage.py")

    assert "tests/test_storage.py" not in _reads(ask, context)


def test_a_listing_whose_root_is_the_package_cannot_place_the_target() -> None:
    # every path sits under todo/, so the listing's root is todo/ itself and
    # the target is not shown by the path the turn names: bare read
    context = "\n".join([_listing(TARGET, "todo/test_storage.py"), TARGET_READ])

    assert _reads(ASK, context) == ["test_storage.py"]


def test_a_truncated_listing_with_relative_paths_takes_the_bare_read() -> None:
    # relative paths give the listing a usable root, so only the truncated
    # check keeps a cut listing from deciding
    raw = "\n".join(["setup.py", TARGET, "tests/test_storage.py"])
    raw += "".join(f"\npad/m{i}.py" for i in range(60))
    context = "\n".join([_render_glob_block("**/*py*", raw), TARGET_READ])

    assert "(truncated)" in context
    assert _reads(ASK, context) == ["test_storage.py"]
