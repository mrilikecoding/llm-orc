"""Workspace imports of a build's target are read first (#182).

``classify._workspace_import_reads`` is a pure function over the rendered
context: given the turn's target it names the workspace files the target
imports at top level, as listed by a complete listing and not yet seen. The
decisions are also driven through ``classify`` as a subprocess, the way the
engine runs it.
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

sys.path.insert(0, str(SCRIPTS))
from classify import _workspace_import_reads  # type: ignore  # noqa: E402

CLI = (
    "import argparse\nimport sys\n\n"
    "from todo.storage import TodoStore\n\n\n"
    "def main(argv=None):\n    return 0\n"
)
LISTING = [
    "todo/__init__.py",
    "todo/cli.py",
    "todo/storage.py",
    "tests/test_storage.py",
]


def _block(header: str, body: str) -> str:
    lines = [f"  {line}" if line else "" for line in body.splitlines()]
    return "\n".join([header, *lines])


def _context(
    listing: list[str] | None,
    reads: dict[str, str],
    *,
    root: str = "/w",
    truncated: bool = False,
    extra: str = "",
) -> str:
    blocks = []
    if listing is not None:
        tag = " (truncated)" if truncated else ""
        blocks.append(
            _block(
                f"assistant: [globbed py{tag}]",
                "\n".join(f"{root}/{path}" if root else path for path in listing),
            )
        )
    for path, body in reads.items():
        shown = f"{root}/{path}" if root else path
        blocks.append(_block(f"assistant: [read {shown}]", body))
    if extra:
        blocks.append(extra)
    return "\n".join(blocks)


def _reads(listing: list[str], target: str, body: str, **kw: Any) -> list[str]:
    reads: list[str] = _workspace_import_reads(
        _context(listing, {target: body}, **kw), target
    )
    return reads


def test_a_workspace_module_the_target_imports_is_requested() -> None:
    assert _reads(LISTING, "todo/cli.py", CLI) == [
        "todo/__init__.py",
        "todo/storage.py",
    ]


@pytest.mark.parametrize("listing", [None, "truncated"], ids=["none", "truncated"])
def test_no_complete_listing_means_no_import_reads(listing: str | None) -> None:
    paths = None if listing is None else LISTING
    context = _context(paths, {"todo/cli.py": CLI}, truncated=listing == "truncated")

    assert _workspace_import_reads(context, "todo/cli.py") == []


def test_an_unusable_listing_means_no_import_reads() -> None:
    context = _context(
        None,
        {"todo/cli.py": CLI},
        extra="assistant: [globbed ** (failed)] pattern echo did not match",
    )

    assert _workspace_import_reads(context, "todo/cli.py") == []


def test_only_the_listing_decides_what_is_a_workspace_module() -> None:
    body = "import json\nimport argparse\nimport requests\nimport todo.missing\n"

    assert _reads(LISTING, "todo/cli.py", body) == []


def test_a_target_the_listing_does_not_show_gets_no_import_reads() -> None:
    listing = ["todo/storage.py"]

    assert _reads(listing, "todo/cli.py", CLI) == []


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("import todo.storage", ["todo/__init__.py", "todo/storage.py"]),
        ("from todo.storage import TodoStore", ["todo/__init__.py", "todo/storage.py"]),
        ("from todo import storage", ["todo/__init__.py", "todo/storage.py"]),
        ("from todo import VERSION", ["todo/__init__.py"]),
        ("from .storage import TodoStore", ["todo/__init__.py", "todo/storage.py"]),
        ("from . import storage", ["todo/__init__.py", "todo/storage.py"]),
        ("from .. import top", ["top.py"]),
        ("from ..top import value", ["top.py"]),
        ("from ... import top", []),
    ],
)
def test_module_to_file_mapping(statement: str, expected: list[str]) -> None:
    listing = [*LISTING, "top.py"]

    assert _reads(listing, "todo/cli.py", statement + "\n") == expected


def test_a_package_module_maps_to_its_init_file() -> None:
    listing = [
        "setup.py",
        "todo/cli.py",
        "todo/store/__init__.py",
        "todo/store/file.py",
    ]
    body = "from todo.store import Store\nimport todo.store.file\n"

    assert _reads(listing, "todo/cli.py", body) == [
        "todo/store/__init__.py",
        "todo/store/file.py",
    ]


def test_a_top_level_module_file_maps_to_itself() -> None:
    listing = ["app.py", "helpers.py"]

    assert _reads(listing, "app.py", "import helpers\n") == ["helpers.py"]


def test_a_same_named_file_in_another_directory_is_not_the_module() -> None:
    listing = ["todo/cli.py", "other/storage.py"]

    assert _reads(listing, "todo/cli.py", CLI) == []


def test_the_relative_level_is_honoured() -> None:
    listing = ["setup.py", "pkg/sub/mod.py", "pkg/sub/storage.py", "pkg/storage.py"]

    assert _reads(listing, "pkg/sub/mod.py", "from ..storage import X\n") == [
        "pkg/storage.py"
    ]
    assert _reads(listing, "pkg/sub/mod.py", "from .storage import X\n") == [
        "pkg/sub/storage.py"
    ]


def test_imports_inside_functions_and_after_the_top_are_not_followed() -> None:
    body = "def main():\n    import todo.storage\n"

    assert _reads(LISTING, "todo/cli.py", body) == []


def test_a_target_that_does_not_parse_gets_no_import_reads() -> None:
    assert _reads(LISTING, "todo/cli.py", "from todo.storage import (\n") == []


def test_a_target_whose_read_is_not_in_view_gets_no_import_reads() -> None:
    context = _context(
        LISTING, {}, extra="assistant: [read /w/todo/cli.py (truncated)] cap"
    )

    assert _workspace_import_reads(context, "todo/cli.py") == []


def test_a_module_already_in_view_is_not_requested_again() -> None:
    context = _context(LISTING, {"todo/cli.py": CLI, "todo/storage.py": "x = 1\n"})

    assert _workspace_import_reads(context, "todo/cli.py") == ["todo/__init__.py"]


def test_a_confirmed_write_counts_as_in_view() -> None:
    wrote = _block("assistant: [wrote /w/todo/storage.py]", "x = 1\n")
    context = _context(LISTING, {"todo/cli.py": CLI}, extra=wrote)

    assert "todo/storage.py" not in _workspace_import_reads(context, "todo/cli.py")


@pytest.mark.parametrize("variant", ["failed", "oversize", "over-budget", "truncated"])
def test_a_module_whose_read_was_attempted_is_not_requested_again(
    variant: str,
) -> None:
    attempt = f"assistant: [read /w/todo/storage.py ({variant})] why"
    context = _context(LISTING, {"todo/cli.py": CLI}, extra=attempt)

    assert "todo/storage.py" not in _workspace_import_reads(context, "todo/cli.py")


def test_a_module_in_another_directory_does_not_count_as_in_view() -> None:
    listing = [*LISTING, "other/storage.py"]
    context = _context(listing, {"todo/cli.py": CLI, "other/storage.py": "y = 2\n"})

    assert "todo/storage.py" in _workspace_import_reads(context, "todo/cli.py")


def test_imports_of_the_imported_modules_are_not_followed() -> None:
    listing = [*LISTING, "todo/util.py"]
    context = _context(
        listing,
        {"todo/cli.py": CLI, "todo/storage.py": "from todo.util import x\n"},
    )

    assert _workspace_import_reads(context, "todo/cli.py") == ["todo/__init__.py"]


def test_at_most_eight_import_reads_in_order_of_appearance() -> None:
    names = [f"m{i}" for i in range(12)]
    listing = ["app.py", *(f"{name}.py" for name in names)]
    body = "".join(f"import {name}\n" for name in names)

    assert _reads(listing, "app.py", body) == [f"m{i}.py" for i in range(8)]


def test_the_bound_holds_across_passes() -> None:
    names = [f"m{i}" for i in range(12)]
    listing = ["app.py", *(f"{name}.py" for name in names)]
    body = "".join(f"import {name}\n" for name in names)
    seen = {"app.py": body, **{f"m{i}.py": "x = 1\n" for i in range(8)}}

    assert _workspace_import_reads(_context(listing, seen, root=""), "app.py") == []


def test_a_listing_with_relative_paths_works_without_a_root() -> None:
    assert _reads(LISTING, "todo/cli.py", CLI, root="") == [
        "todo/__init__.py",
        "todo/storage.py",
    ]


def test_an_absolute_target_path_is_matched_by_the_listing() -> None:
    context = _context(LISTING, {"todo/cli.py": CLI})

    assert _workspace_import_reads(context, "/w/todo/cli.py") == [
        "todo/__init__.py",
        "todo/storage.py",
    ]


def _classify(turn: dict[str, Any]) -> dict[str, Any]:
    envelope = json.dumps({"input": json.dumps(turn)})
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "classify.py")],
        input=envelope,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


ASK = "In todo/cli.py, add a done command that marks a todo complete by id."


def test_the_build_asks_for_the_imported_modules_after_the_target_read() -> None:
    context = _context(LISTING, {"todo/cli.py": CLI})

    decision = _classify({"task": ASK, "context": context})

    assert decision["target"] == "need-files"
    assert decision["needs_files"] == ["todo/__init__.py", "todo/storage.py"]


def test_the_build_goes_ahead_once_the_imports_are_in_view() -> None:
    context = _context(
        LISTING,
        {"todo/cli.py": CLI, "todo/__init__.py": "", "todo/storage.py": "x = 1\n"},
    )

    decision = _classify({"task": ASK, "context": context})

    assert decision["target"] == "code-seat"


def test_a_fix_led_turn_with_a_listing_reads_the_imports() -> None:
    context = _context(LISTING, {"todo/cli.py": CLI})

    decision = _classify(
        {"task": "Fix the bug in todo/cli.py where main crashes", "context": context}
    )

    assert decision["target"] == "need-files"
    assert decision["needs_files"][:2] == ["todo/__init__.py", "todo/storage.py"]


def test_a_tests_only_turn_with_a_listing_reads_the_imports() -> None:
    context = _context(LISTING, {"todo/cli.py": CLI})

    decision = _classify({"task": "Write tests for todo/cli.py", "context": context})

    assert decision["target"] == "need-files"
    assert decision["needs_files"] == ["todo/__init__.py", "todo/storage.py"]


@pytest.mark.parametrize(
    "task",
    [
        "Fix the bug in todo/cli.py where main crashes",
        "Write tests for todo/cli.py",
        "In todo/cli.py, add a done command",
    ],
)
def test_without_a_listing_a_non_stdlib_import_asks_for_one(task: str) -> None:
    context = _context(None, {"todo/cli.py": CLI}, root="")

    decision = _classify({"task": task, "context": context})

    assert decision["target"] == "need-glob", decision


@pytest.mark.parametrize(
    "task",
    ["Fix the bug in todo/cli.py where main crashes", "Write tests for todo/cli.py"],
)
def test_stdlib_only_imports_ask_for_no_listing(task: str) -> None:
    body = "from __future__ import annotations\nimport json\nimport os.path\n"
    context = _context(None, {"todo/cli.py": body}, root="")

    decision = _classify({"task": task, "context": context})

    assert decision["target"] != "need-glob", decision


def test_a_relative_import_counts_as_a_non_stdlib_import() -> None:
    context = _context(None, {"todo/cli.py": "from . import storage\n"}, root="")

    decision = _classify({"task": "Write tests for todo/cli.py", "context": context})

    assert decision["target"] == "need-glob", decision


@pytest.mark.parametrize(
    "block",
    [
        "assistant: [globbed py (truncated)]\n  todo/cli.py",
        "assistant: [globbed py (failed)] boom",
    ],
)
def test_a_listing_already_in_the_conversation_is_never_asked_for_again(
    block: str,
) -> None:
    context = _context(None, {"todo/cli.py": CLI}, root="", extra=block)

    decision = _classify({"task": "Write tests for todo/cli.py", "context": context})

    assert decision["target"] != "need-glob", decision
    assert decision["needs_files"] == []


def test_a_target_whose_read_is_not_in_view_asks_for_no_listing() -> None:
    decision = _classify({"task": "Write tests for todo/cli.py", "context": ""})

    assert decision["target"] == "need-files"
    assert decision["needs_files"] == ["todo/cli.py"]


def test_only_py_targets_are_parsed() -> None:
    listing = ["calc.py", "app.js"]

    assert _reads(listing, "app.js", "import calc\n") == []


def test_a_pathological_body_does_not_crash() -> None:
    body = "import calc\nx = 1" + "+1" * 100000 + "\n"

    assert _reads(["app.py", "calc.py"], "app.py", body) == []


def test_a_leading_byte_order_mark_is_stripped() -> None:
    assert _reads(["app.py", "calc.py"], "app.py", "﻿import calc\n") == ["calc.py"]


def test_the_package_wins_over_a_module_of_the_same_name() -> None:
    listing = ["app.py", "calc.py", "calc/__init__.py"]

    assert _reads(listing, "app.py", "import calc\n") == ["calc/__init__.py"]


def test_a_truncated_listing_with_relative_paths_gives_no_import_reads() -> None:
    context = _context(LISTING, {"todo/cli.py": CLI}, root="", truncated=True)

    assert _workspace_import_reads(context, "todo/cli.py") == []


def test_an_unparseable_target_is_not_scanned_for_import_lines() -> None:
    body = "from todo.storage import TodoStore\ndef broken(:\n"

    assert _reads(LISTING, "todo/cli.py", body) == []


def test_a_complete_write_followed_by_a_truncated_read_is_not_parsed() -> None:
    wrote = _block("assistant: [wrote /w/todo/cli.py]", CLI)
    context = "\n".join(
        [
            _context(LISTING, {}, extra=wrote),
            "assistant: [read /w/todo/cli.py (truncated)] client read cap",
        ]
    )

    assert _workspace_import_reads(context, "todo/cli.py") == []


def test_the_latest_of_two_blocks_of_the_target_is_the_one_parsed() -> None:
    older = _block("assistant: [read /w/todo/cli.py]", "import json\n")
    newer = _block("assistant: [wrote /w/todo/cli.py]", CLI)
    context = "\n".join([_context(LISTING, {}, extra=older), newer])

    assert _workspace_import_reads(context, "todo/cli.py") == [
        "todo/__init__.py",
        "todo/storage.py",
    ]
    context = "\n".join([_context(LISTING, {}, extra=newer), older])
    assert _workspace_import_reads(context, "todo/cli.py") == []


def test_a_write_the_rendering_could_not_show_is_requested_as_an_import() -> None:
    # #84 B1: the header says the file exists, not that it is in view
    marked = "assistant: [wrote /w/todo/storage.py (over-budget)]"
    context = _context(LISTING, {"todo/cli.py": CLI}, extra=marked)

    assert "todo/storage.py" in _workspace_import_reads(context, "todo/cli.py")
