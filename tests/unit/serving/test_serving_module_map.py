"""The module map: how each workspace file is imported, in the round input
(#119, docs/plans/2026-11-28-module-map).

The seats guessed ``todo.storage`` for a flat workspace. classify now adds a
block of ``<path> -> from <module> import <names>`` lines, built from the
paths it already reads, to the input of a seat that writes code. These pins
cover the block's bytes, where it goes and when, and that every reader of the
round input reads the same things with it as without it.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
CLASSIFY = SCRIPTS / "classify.py"
sys.path.insert(0, str(SCRIPTS))

NONE = "test_none.py"  # a test file: the task's file gets no line
HEADER = "Workspace modules and how to import each:"
REQUEST = "\n\nCurrent request: "
HELD = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"

TODO = "def add_todo(todos, task):\n    todos.append(task)\n"
FLAT_LISTING = (
    "assistant: [globbed py]\n"
    "  /w/test_todo.py\n"
    "  /w/todo.py\n"
    "  /w/calc.py\n"
    "  /w/test_buggy.py\n"
    "  /w/buggy.py\n"
    "  /w/metrics.py"
)


def indented(body: str) -> str:
    return "".join(f"  {line}\n" for line in body.splitlines()).rstrip("\n")


def wrote(path: str, body: str = TODO) -> str:
    return f"assistant: [wrote {path}]\n{indented(body)}"


def read(path: str, body: str = TODO) -> str:
    return f"assistant: [read {path}]\n{indented(body)}"


FLAT_CONTEXT = "\n".join(
    [
        wrote("todo.py"),
        FLAT_LISTING,
        'user: "write tests for todo.py"',
        wrote("test_todo.py", "from todo import add_todo\n"),
        "assistant: Wrote test_todo.py.",
    ]
)
FLAT_BLOCK = (
    f"{HEADER}\n"
    "  storage.py (this task's file) -> from storage import <the names you test>\n"
    "  todo.py -> from todo import <names>\n"
    "  calc.py -> from calc import <names>\n"
    "  buggy.py -> from buggy import <names>\n"
    "  metrics.py -> from metrics import <names>"
)

PACKAGE_LISTING = (
    "assistant: [globbed py]\n"
    "  /w/todo/__init__.py\n"
    "  /w/todo/storage.py\n"
    "  /w/todo/cli.py\n"
    "  /w/tests/test_storage.py"
)
PACKAGE_CONTEXT = "\n".join(
    [PACKAGE_LISTING, read("todo/storage.py", "class TodoStore:\n    pass\n")]
)
PACKAGE_BLOCK = (
    f"{HEADER}\n"
    "  todo/cli.py (this task's file) -> from todo.cli import <the names you test>\n"
    "  todo/storage.py -> from todo.storage import <names>\n"
    "  todo/__init__.py -> from todo import <names>"
)


@pytest.fixture(scope="module")
def classify() -> Any:
    return importlib.import_module("classify")


def decide(
    task: str, context: str = "", read_paths: list[str] | None = None, **extra: Any
) -> dict[str, Any]:
    turn = {"task": task, "context": context, "read_paths": read_paths or [], **extra}
    out = subprocess.run(
        [sys.executable, str(CLASSIFY)],
        input=json.dumps({"input": json.dumps(turn)}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    decision: dict[str, Any] = json.loads(out)
    return decision


def plain_input(context: str, task: str) -> str:
    """The round input as it was before the block existed."""
    return f"Conversation so far:\n{context.strip()}{REQUEST}{task}"


# --- the block's bytes (invariant 1) ---------------------------------------


def test_flat_workspace_block_lists_the_target_first_and_no_test_files(
    classify: Any,
) -> None:
    assert classify.module_map_block("storage.py", FLAT_CONTEXT) == FLAT_BLOCK


def test_package_workspace_block_uses_dotted_imports(classify: Any) -> None:
    block = classify.module_map_block("todo/cli.py", PACKAGE_CONTEXT)

    assert block == PACKAGE_BLOCK


def test_a_test_file_target_gets_no_line_but_the_module_under_test_does(
    classify: Any,
) -> None:
    """A tests-only turn: the test-writer must not be invited to import its
    own test file, so the task's file has no line. The module under test is
    in view and keeps its line, which is what the tests seat needs."""
    context = "\n".join([read("todo.py"), FLAT_LISTING])

    block = classify.module_map_block("test_todo.py", context)

    assert block.splitlines()[:2] == [HEADER, "  todo.py -> from todo import <names>"]
    assert "test_" not in block


def test_a_target_in_view_is_listed_once_as_the_task_file(classify: Any) -> None:
    block = classify.module_map_block("todo.py", read("todo.py"))

    assert block == (
        f"{HEADER}\n  todo.py (this task's file) -> "
        "from todo import <the names you test>"
    )


def test_files_in_view_precede_listing_files(classify: Any) -> None:
    context = "\n".join(["assistant: [globbed py]\n  /w/a.py\n  /w/b.py", read("c.py")])

    block = classify.module_map_block("x.py", context)

    assert block.splitlines()[1:] == [
        "  x.py (this task's file) -> from x import <the names you test>",
        "  c.py -> from c import <names>",
        "  a.py -> from a import <names>",
        "  b.py -> from b import <names>",
    ]


def test_no_lines_means_no_block(classify: Any) -> None:
    assert classify.module_map_block("x.py", "") != ""  # the target alone
    assert classify.module_map_block(NONE, "user: hi") == ""
    assert classify.module_map_block("", "") == ""


@pytest.mark.parametrize("target", ["README.md", "app.js", ""])
def test_a_target_that_is_not_python_gets_no_block_whatever_is_in_view(
    classify: Any, target: str
) -> None:
    assert (
        classify.module_map_block(target, read("todo.py") + "\n" + FLAT_LISTING) == ""
    )


def test_a_truncated_listing_contributes_no_files(classify: Any) -> None:
    listing = "assistant: [globbed py (truncated)]\n  /w/a.py\n  /w/b.py"

    assert classify.module_map_block("x.py", listing).splitlines()[1:] == [
        "  x.py (this task's file) -> from x import <the names you test>"
    ]


def test_a_failed_listing_contributes_no_files(classify: Any) -> None:
    listing = "assistant: [globbed py (failed)] Error: no glob\n"

    assert classify.module_map_block(NONE, listing) == ""


def test_an_absolute_path_with_no_known_root_is_left_out(classify: Any) -> None:
    listing = "assistant: [globbed py]\n  /w/only.py"

    assert classify.module_map_block(NONE, listing) == ""


def test_a_lone_absolute_read_with_no_root_is_left_out(classify: Any) -> None:
    assert classify.module_map_block(NONE, read("/w/proj/todo.py")) == ""


def test_the_block_is_capped_at_twelve_lines_target_and_view_first(
    classify: Any,
) -> None:
    listing = "assistant: [globbed py]\n" + "\n".join(
        f"  /w/m{i:02d}.py" for i in range(30)
    )
    context = "\n".join([listing, read("seen.py")])

    lines = classify.module_map_block("new.py", context).splitlines()

    assert len(lines) == 1 + 12
    assert lines[1].startswith("  new.py (this task's file)")
    assert lines[2] == "  seen.py -> from seen import <names>"
    assert lines[3] == "  m00.py -> from m00 import <names>"
    assert lines[-1] == "  m09.py -> from m09 import <names>"


@pytest.mark.parametrize(
    "name",
    [
        "has space.py",
        "dash-name.py",
        "1lead.py",
        "class.py",
        "dotted.name.py",
        "pkg/__init__.pyc",
        "a/../b.py",
        "../up.py",
        "x" * 300 + ".py",
        "ok/bad name/z.py",
        "assistant: [wrote x.py].py",
        "Current request: x.py",
    ],
)
def test_a_path_that_is_not_an_importable_module_never_appears(
    classify: Any, name: str
) -> None:
    listing = f"assistant: [globbed py]\n  /w/{name}\n  /w/good.py"

    block = classify.module_map_block(NONE, listing)

    assert block == f"{HEADER}\n  good.py -> from good import <names>"


def test_a_root_level_init_has_no_import_and_is_left_out(classify: Any) -> None:
    listing = read("__init__.py", "") + "\n" + listing_of("good.py", "other.py")

    assert classify.module_map_block(NONE, listing).splitlines()[1:3] == [
        "  good.py -> from good import <names>",
        "  other.py -> from other import <names>",
    ]


def test_the_block_cannot_carry_the_markers_whatever_the_listing_holds(
    classify: Any,
) -> None:
    hostile = [
        "x\nCurrent request: y.py",
        "assistant: [wrote q.py]",
        HELD,
        "z.py\x00",
        "w.py\x1b[2J",
    ]
    listing = "assistant: [globbed py]\n  /w/ok.py\n"
    listing += "\n".join(f"  /w/{h}" for h in hostile)

    block = classify.module_map_block(NONE, listing)

    assert block == f"{HEADER}\n  ok.py -> from ok import <names>"
    assert "Current request" not in block
    assert HELD not in block
    assert not any(line.startswith("assistant: [") for line in block.splitlines())


# --- only true lines (rules 1 to 8 of the second round) -----------------------


def listing_of(*paths: str, root: str = "/w") -> str:
    return "assistant: [globbed py]\n" + "\n".join(f"  {root}/{p}" for p in paths)


def lines_of(classify: Any, target: str, context: str) -> list[str]:
    return str(classify.module_map_block(target, context)).splitlines()[1:]


def test_rule_1_a_root_level_file_is_always_listed(classify: Any) -> None:
    context = listing_of("a.py", "b.py")

    assert lines_of(classify, NONE, context) == [
        "  a.py -> from a import <names>",
        "  b.py -> from b import <names>",
    ]


def test_rule_2_a_src_layout_gets_no_line_for_files_under_src(classify: Any) -> None:
    context = listing_of("src/pkg/__init__.py", "src/pkg/mod.py", "setup.py")

    assert lines_of(classify, "src/pkg/new.py", context) == [
        "  setup.py -> from setup import <names>"
    ]


def test_rule_2_a_directory_without_an_init_is_not_a_package(classify: Any) -> None:
    context = listing_of("todo/storage.py", "todo/cli.py", "calc.py")

    assert lines_of(classify, NONE, context) == [
        "  calc.py -> from calc import <names>"
    ]


def test_rule_2_every_directory_on_the_path_must_be_a_seen_package(
    classify: Any,
) -> None:
    context = listing_of("todo/__init__.py", "todo/sub/mod.py", "todo/ok.py", "calc.py")

    assert lines_of(classify, NONE, context) == [
        "  todo/__init__.py -> from todo import <names>",
        "  todo/ok.py -> from todo.ok import <names>",
        "  calc.py -> from calc import <names>",
    ]


def test_rule_2_an_init_in_view_counts_as_seen(classify: Any) -> None:
    context = read("pkg/__init__.py", "") + "\n" + listing_of("pkg/mod.py", "calc.py")

    assert lines_of(classify, NONE, context) == [
        "  pkg/__init__.py -> from pkg import <names>",
        "  pkg/mod.py -> from pkg.mod import <names>",
        "  calc.py -> from calc import <names>",
    ]


def test_rule_2_a_target_in_a_seen_package_chain_is_listed(classify: Any) -> None:
    context = listing_of("todo/__init__.py", "todo/storage.py", "calc.py")

    assert lines_of(classify, "todo/cli.py", context)[0] == (
        "  todo/cli.py (this task's file) -> from todo.cli import <the names you test>"
    )


def test_rule_2_a_target_in_an_unseen_directory_gets_no_target_line(
    classify: Any,
) -> None:
    context = listing_of("calc.py", "buggy.py")

    block = classify.module_map_block("todo/cli.py", context)

    assert block.splitlines()[1] == "  calc.py -> from calc import <names>"
    assert "this task's file" not in block
    assert classify.module_map_block("todo/cli.py", "user: hi") == ""


def test_rule_3_a_listing_rooted_inside_a_package_gives_no_block(
    classify: Any,
) -> None:
    context = listing_of("__init__.py", "storage.py", root="/w/todo")

    assert classify.module_map_block("todo/cli.py", context) == ""


def test_rule_3_the_review_case_through_classify_is_byte_identical_to_main() -> None:
    context = listing_of("__init__.py", "storage.py", root="/w/todo")
    task = "create todo/cli.py with a main function"

    decision = decide(task, context)

    assert decision["target"] == "code-seat", decision["target"]
    assert decision["dispatch_input"] == plain_input(context, task)


def test_rule_3_a_relative_listing_with_a_root_init_gives_no_block(
    classify: Any,
) -> None:
    context = "assistant: [globbed py]\n  __init__.py\n  storage.py"

    assert classify.module_map_block("x.py", context) == ""


def test_rule_4_a_module_shadowed_by_a_package_is_left_out(classify: Any) -> None:
    context = listing_of("a.py", "a/__init__.py", "b.py", "pkg/__init__.py", "pkg/c.py")
    context += "\n  /w/pkg/c/__init__.py"

    assert lines_of(classify, NONE, context) == [
        "  a/__init__.py -> from a import <names>",
        "  b.py -> from b import <names>",
        "  pkg/__init__.py -> from pkg import <names>",
        "  pkg/c/__init__.py -> from pkg.c import <names>",
    ]


def test_rule_4_a_target_shadowed_by_a_package_gets_no_line(classify: Any) -> None:
    context = listing_of("a/__init__.py", "x.py")

    assert lines_of(classify, "a.py", context) == [
        "  a/__init__.py -> from a import <names>",
        "  x.py -> from x import <names>",
    ]


def test_rule_5_the_task_file_is_not_listed_when_it_is_a_test_file(
    classify: Any,
) -> None:
    context = listing_of("todo.py", "calc.py")

    assert lines_of(classify, "test_todo.py", context) == [
        "  todo.py -> from todo import <names>",
        "  calc.py -> from calc import <names>",
    ]
    assert lines_of(classify, "tests/test_todo.py", context) == lines_of(
        classify, "test_todo.py", context
    )


def test_rule_6_a_non_python_target_has_no_block(classify: Any) -> None:
    for target in ("README.md", "app.js", "notes.txt"):
        assert classify.module_map_block(target, listing_of("todo.py")) == ""


@pytest.mark.parametrize(
    "target",
    ["w/storage.py", "Users/me/proj/storage.py", "/w/storage.py", "~/storage.py"],
)
def test_rule_7_a_target_spelled_from_outside_the_root_gets_no_line(
    classify: Any, target: str
) -> None:
    block = classify.module_map_block(target, listing_of("todo.py", "calc.py"))

    assert block.splitlines()[1] == "  todo.py -> from todo import <names>"
    assert "this task's file" not in block


def test_rule_8_a_truncated_relative_listing_contributes_no_lines(
    classify: Any,
) -> None:
    context = "assistant: [globbed py (truncated)]\n  a.py\n  b.py"

    assert classify.module_map_block(NONE, context) == ""


def test_rule_8_an_unusable_relative_listing_contributes_no_lines(
    classify: Any,
) -> None:
    context = "assistant: [globbed py (failed)] Error: bad glob\n  a.py\n  b.py"

    assert classify.module_map_block(NONE, context) == ""


# --- an established root (a stripped path is a guess otherwise) --------------


def stem_listing(stem: str, *paths: str, root: str = "/w") -> str:
    return f"assistant: [globbed {stem}]\n" + "\n".join(f"  {root}/{p}" for p in paths)


def test_root_a_stem_that_cannot_match_an_init_leaves_a_package_dir_unproven(
    classify: Any,
) -> None:
    context = stem_listing("storage", "todo/storage.py", "todo/storage_cli.py")

    assert classify.module_map_block("todo/cli.py", context) == ""


def test_root_a_stem_limited_listing_with_a_flat_looking_root_gives_no_lines(
    classify: Any,
) -> None:
    context = stem_listing("storage", "storage.py", "storage_cli.py")

    assert classify.module_map_block(NONE, context) == ""


def test_root_two_absolute_reads_in_one_directory_get_no_line(classify: Any) -> None:
    context = "\n".join([read("/w/todo/storage.py"), read("/w/todo/cli.py")])

    assert classify.module_map_block(NONE, context) == ""


def test_root_a_suffix_matched_read_is_not_added_to_the_view(classify: Any) -> None:
    context = read("/w/todo/storage.py")

    assert classify._paths_in_view(context, "storage.py") == []
    assert lines_of(classify, "storage.py", context) == [
        "  storage.py (this task's file) -> from storage import <the names you test>"
    ]


def test_root_wire_relative_paths_still_get_their_lines(classify: Any) -> None:
    context = "\n".join([read("a.py"), wrote("b.py")])

    assert lines_of(classify, NONE, context) == [
        "  a.py -> from a import <names>",
        "  b.py -> from b import <names>",
    ]


def test_root_a_py_listing_with_absolute_reads_resolved_by_it_is_listed(
    classify: Any,
) -> None:
    context = "\n".join([listing_of("a.py", "b.py"), read("/w/c.py")])

    assert lines_of(classify, NONE, context) == [
        "  c.py -> from c import <names>",
        "  a.py -> from a import <names>",
        "  b.py -> from b import <names>",
    ]


@pytest.mark.parametrize(
    ("stem", "listed"),
    [("py", True), ("init,storage", True), ("storage,todo", False), ("t", True)],
)
def test_root_a_listing_counts_only_when_a_stem_could_match_an_init(
    classify: Any, stem: str, listed: bool
) -> None:
    context = stem_listing(stem, "a.py", "b.py")

    expected = ["  a.py -> from a import <names>", "  b.py -> from b import <names>"]
    assert lines_of(classify, NONE, context) == (expected if listed else [])


def test_root_an_absolute_read_under_a_stem_limited_listing_gets_no_line(
    classify: Any,
) -> None:
    context = "\n".join(
        [
            stem_listing("storage", "todo/storage.py", "todo/storage_cli.py"),
            read("/w/todo/storage.py"),
        ]
    )

    assert classify.module_map_block(NONE, context) == ""


def test_root_a_later_stem_limited_listing_is_the_one_that_counts(
    classify: Any,
) -> None:
    context = "\n".join(
        [
            stem_listing("py", "a.py", "b.py"),
            stem_listing("storage", "todo/storage.py", "todo/storage_cli.py"),
        ]
    )

    assert classify.module_map_block(NONE, context) == ""


# --- where it goes and when (invariants 2 and 4, decision layer) ------------


def test_a_build_decision_carries_the_block_between_conversation_and_request() -> None:
    task = "create storage.py with save_todos and load_todos using json"

    decision = decide(task, FLAT_CONTEXT)

    assert decision["target"] == "code-seat"
    assert decision["dispatch_input"] == (
        f"Conversation so far:\n{FLAT_CONTEXT}\n\n{FLAT_BLOCK}{REQUEST}{task}"
    )


def test_a_tests_only_decision_carries_the_block() -> None:
    context = "\n".join([FLAT_LISTING, read("todo.py")])

    decision = decide("write tests for todo.py", context)

    assert decision["target"] == "tests-seat"
    assert decision["file"] == "test_todo.py"
    block = decision["dispatch_input"].split(REQUEST)[0].split("\n\n")[-1]
    assert block.splitlines()[:2] == [HEADER, "  todo.py -> from todo import <names>"]
    assert "test_todo" not in block


def test_a_build_then_tests_decision_carries_the_block() -> None:
    task = "In todo/cli.py, add main(). Add tests for it in tests/test_cli.py."
    context = "\n".join(
        [PACKAGE_CONTEXT, read("todo/cli.py", "def helper():\n    pass\n")]
    )

    decision = decide(task, context)

    assert decision["target"] == "code-seat", decision["target"]
    assert decision["dispatch_input"].endswith(f"\n\n{PACKAGE_BLOCK}{REQUEST}{task}")


def test_a_fix_led_decision_carries_the_block() -> None:
    context = "\n".join(
        [
            FLAT_LISTING,
            read("todo.py"),
            read("test_todo.py", "def test_a():\n    pass\n"),
        ]
    )

    decision = decide("fix the bug in todo.py", context, ["todo.py", "test_todo.py"])

    assert decision["target"] == "code-seat", decision["target"]
    assert decision["dispatch_input"].count(HEADER) == 1


def refix_decision(task: str, context: str) -> dict[str, Any]:
    return decide(
        task,
        context,
        wrote_path="todo.py",
        wrote_content="x = 1",
        write_count=1,
    )


# an exception raised inside the target (pytest's frame shape): the failing
# run exercises todo.py, so the re-fix stands (#182)
RAN = (
    "assistant: [ran pytest -q]\n  F....\n"
    "  todo.py:2: TypeError\n  1 failed, 4 passed in 0.02s"
)


def test_a_re_fix_decision_carries_the_block_before_the_prior_code() -> None:
    task = "fix the divide bug in todo.py"
    context = "\n".join([FLAT_LISTING, read("todo.py"), RAN])

    decision = refix_decision(task, context)

    assert decision["target"] == "re-fix", decision["target"]
    head, _, rest = decision["dispatch_input"].partition(
        "\n\n[PRIOR CODE: this turn's write, before the re-fix]\n"
    )
    assert head.count(HEADER) == 1
    assert rest == f"  x = 1\n\nCurrent request: {task}"


@pytest.mark.parametrize(
    ("task", "context"),
    [
        ("explain todo.py", read("todo.py")),
        ("what does todo.py do", FLAT_CONTEXT),
        ("what was the first thing you built", FLAT_CONTEXT),
        ("run the tests", FLAT_CONTEXT),
        ("create storage.py with save_todos", "user: hi\n" + FLAT_LISTING[:0]),
    ],
    ids=["explain", "explain-question", "recall", "run", "no-listing-build"],
)
def test_turns_that_do_not_write_code_carry_no_block(task: str, context: str) -> None:
    decision = decide(task, context)

    assert HEADER not in decision["dispatch_input"]


@pytest.mark.parametrize(
    ("task", "context"),
    [
        ("create storage.py with save_todos", ""),
        ("create README.md with a title", "user: hi\n" + read("todo.py")),
    ],
    ids=["no-conversation", "non-python-target"],
)
def test_no_lines_leaves_the_input_byte_identical(task: str, context: str) -> None:
    decision = decide(task, context)

    expected = plain_input(context, task) if context else task
    assert decision["dispatch_input"] == expected
    assert HEADER not in decision["dispatch_input"]


@pytest.mark.parametrize(
    "task",
    ["create storage.py with save_todos", "fix the bug in todo.py"],
)
def test_the_requirement_after_the_marker_is_the_clean_task(task: str) -> None:
    context = "\n".join([FLAT_LISTING, read("todo.py")])

    decision = decide(task, context)

    assert decision["dispatch_input"].rsplit(REQUEST, 1)[1] == task


# --- every reader reads the same with and without the block (invariant 3) ----

HAZARDS = {
    "after-glob": [
        FLAT_LISTING,
    ],
    "after-wrote-with-indented-last-line": [
        "assistant: [globbed py]\n  /w/todo.py\n  /w/calc.py",
        wrote("todo.py", "def f():\n    return 1\n    # tail\n"),
    ],
    "after-read": [
        "assistant: [globbed py]\n  /w/todo.py\n  /w/calc.py",
        read("calc.py", "def g():\n    return 2\n"),
    ],
    "after-wrote-then-read-package": [PACKAGE_LISTING, read("todo/storage.py")],
}


def pair(
    task: str, blocks: list[str], read_paths: list[str] | None = None
) -> tuple[str, str]:
    """(without, with) the block, the with side as classify composes it."""
    context = "\n".join(blocks)
    decision = decide(task, context, read_paths)
    assert decision["target"] in ("code-seat", "tests-seat"), decision["target"]
    assert HEADER in decision["dispatch_input"]
    return plain_input(context, task), decision["dispatch_input"]


def run_script(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / name)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    parsed: dict[str, Any] = json.loads(out)
    return parsed


@pytest.mark.parametrize("case", sorted(HAZARDS))
def test_the_workspace_and_listing_readers_ignore_the_block(case: str) -> None:
    helpers = importlib.import_module("_helpers")
    without, with_block = pair("create storage.py with save_to", HAZARDS[case])

    for whole in (False, True):
        a = without if whole else without.rsplit(REQUEST, 1)[0]
        b = with_block if whole else with_block.rsplit(REQUEST, 1)[0]
        assert helpers.raw_workspace_entries(b) == helpers.raw_workspace_entries(a)
        assert helpers.resolve_workspace_entries(b, "x.py") == (
            helpers.resolve_workspace_entries(a, "x.py")
        )
        assert helpers.workspace(b) == helpers.workspace(a)
        assert helpers.glob_listing(b) == helpers.glob_listing(a)
        assert helpers.glob_listing_root(b) == helpers.glob_listing_root(a)


@pytest.mark.parametrize("case", sorted(HAZARDS))
def test_the_gate_gather_reads_the_same_requirement_and_workspace(case: str) -> None:
    without, with_block = pair("create storage.py with save_to", HAZARDS[case])

    assert run_script("accept_gather.py", {"input_data": with_block}) == run_script(
        "accept_gather.py", {"input_data": without}
    )
    assert run_script("tests_gather.py", {"input_data": with_block}) == run_script(
        "tests_gather.py", {"input_data": without}
    )


@pytest.mark.parametrize("case", sorted(HAZARDS))
def test_the_held_tests_marker_and_fence_are_read_the_same(case: str) -> None:
    without, with_block = pair("create storage.py with save_to", HAZARDS[case])
    held = f"\n\n[note]\n\n{HELD}\n```python\ndef test_a():\n    assert 1\n```"

    assert run_script(
        "accept_gather.py", {"input_data": with_block + held}
    ) == run_script("accept_gather.py", {"input_data": without + held})


BUGGY = "def scale(values, factor):\n    return [v * factor for v in values]\n"
RED = (
    "import pytest\n\nfrom buggy import scale\n\n\n"
    "def test_scale_empty_raises():\n"
    '    with pytest.raises(ValueError, match="no values"):\n'
    "        scale([], 2)\n"
)


def test_the_spec_node_and_the_router_route_the_same() -> None:
    blocks = [read("buggy.py", BUGGY), read("test_buggy.py", RED)]
    without, with_block = pair(
        "fix the bug in buggy.py", blocks, ["buggy.py", "test_buggy.py"]
    )

    held_without = run_script("existing_spec.py", {"input_data": without})
    held_with = run_script("existing_spec.py", {"input_data": with_block})

    assert HELD in held_without["held_input"]
    assert held_with["held_input"].startswith(with_block)
    assert (
        held_with["held_input"][len(with_block) :]
        == (held_without["held_input"][len(without) :])
    )
    routed = run_script("route_round.py", {"input_data": with_block})
    plain = run_script("route_round.py", {"input_data": without})
    assert routed == {**plain, "round_input": with_block}


@pytest.mark.parametrize("case", sorted(HAZARDS))
def test_the_companion_node_reads_the_same_inputs(case: str) -> None:
    task = "Create f.py with f(). Add tests for it in test_f.py."
    without, with_block = pair(task, HAZARDS[case])
    gather = {"requirement": task, "code": "def f():\n    return 1\n", "tests": ""}

    def companion(text: str) -> dict[str, Any]:
        payload = {
            "input_data": text,
            "dependencies": {"gather": {"response": json.dumps(gather)}},
        }
        return run_script("companion_tests.py", payload)

    assert companion(with_block) == companion(without)


def test_the_retry_input_carries_the_block_once() -> None:
    _, with_block = pair("create storage.py with save_to", HAZARDS["after-glob"])
    envelope = run_script(
        "build_gated_envelope.py",
        {
            "input_data": with_block,
            "dependencies": {
                "accept_gate": {"response": json.dumps({"accept": False})},
                "executor": {"response": json.dumps({"report": "r"})},
                "code_writer": {"response": "```python\nx = 1\n```"},
            },
        },
    )

    retry = envelope["diagnostics"]["retry_input"]
    assert retry.startswith(with_block)
    assert retry.count(HEADER) == 1


def test_the_re_fix_gather_reads_the_same_conversation_and_task() -> None:
    task = "fix the bug in todo.py"
    context = "\n".join(
        [
            FLAT_LISTING,
            read("test_todo.py", "def test_a():\n    assert 1 == 2\n"),
            RAN,
        ]
    )
    marker = "[PRIOR CODE: this turn's write, before the re-fix]"
    with_block = refix_decision(task, context)["dispatch_input"]
    without = (
        f"Conversation so far:\n{context}\n\n{marker}\nx = 1\n\nCurrent request: {task}"
    )

    assert HEADER in with_block
    assert run_script("refix_gather.py", {"input_data": with_block}) == run_script(
        "refix_gather.py", {"input_data": without}
    )
