"""For one path, the latest observation of its content wins (#123).

An observation is a confirmed write by the serve or a read the client
answered. Order is the position of the tool call in the conversation, never
rendered text. A read after the last write replaces the written block; a
write after a read supersedes the read; a later read that came back cut or
too big is still the latest view and renders as the marked variant, so a
partial body is never materialized as the file.
"""

from __future__ import annotations

from llm_orc.core.session.messages import ChatMessage
from llm_orc.web.serving.serving_ensemble_caller import _render_context
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _read_tool_call,
    _write_tool_call,
)
from tests.unit.web.test_serving_write_confirmation import _OPENCODE_OK, _msg

OLD = "def old():\n    return 1\n"
NEW = "def new():\n    return 2\n"


def _wrote(call_id: str, body: str) -> list[ChatMessage]:
    return [
        _msg("assistant", tool_calls=(_write_tool_call(call_id, "m.py", body),)),
        _msg("tool", _OPENCODE_OK, tool_call_id=call_id),
    ]


def _read(call_id: str, result: str) -> list[ChatMessage]:
    return [
        _msg("assistant", tool_calls=(_read_tool_call(call_id, "m.py"),)),
        _msg("tool", result, tool_call_id=call_id),
    ]


def _context(*parts: list[ChatMessage]) -> str:
    history = [_msg("user", "write m.py"), *(m for part in parts for m in part)]
    return _render_context([*history, _msg("assistant", "done"), _msg("user", "go")])


def test_a_read_after_the_write_replaces_the_written_block() -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "edit it"),
            *_read("r1", NEW),
        ]
    )

    assert "[read m.py]" in rendered
    assert "def new()" in rendered
    assert "[wrote m.py]" not in rendered
    assert "def old()" not in rendered


def test_a_write_after_the_read_still_wins() -> None:
    rendered = _context(_read("r1", OLD), _wrote("w1", NEW))

    assert "[wrote m.py]" in rendered
    assert "def new()" in rendered
    assert "[read m.py" not in rendered


def test_a_write_the_client_never_confirmed_does_not_beat_a_read() -> None:
    unconfirmed = [
        _msg("assistant", tool_calls=(_write_tool_call("w9", "m.py", OLD),)),
    ]
    rendered = _context(_read("r1", NEW), unconfirmed)

    assert "[read m.py]" in rendered
    assert "def old()" not in rendered


def test_a_later_read_cut_by_the_client_is_the_view_and_the_old_body_is_gone() -> None:
    cut = "def new():\n(Output capped at 50 KB. Showing lines 1-1.)"
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "edit it"),
            *_read("r1", cut),
        ]
    )

    assert "[read m.py (truncated)]" in rendered
    assert "[wrote m.py]" not in rendered
    assert "def old()" not in rendered


def test_a_later_read_too_big_to_hold_is_the_view_and_the_old_body_is_gone() -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "edit it"),
            *_read("r1", "x = 1\n" * 40000),
        ]
    )

    assert "[read m.py (oversize)]" in rendered
    assert "def old()" not in rendered


# --- one file, several spellings; what counts as a read (#123) ---------------


def _call(call_id: str, name: str, **arguments: str) -> dict[str, object]:
    import json

    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _blocks(rendered: str, needle: str) -> list[str]:
    return [
        line
        for line in rendered.splitlines()
        if line.startswith(("assistant: [wrote ", "assistant: [read "))
        and needle in line
    ]


def _glob_turn(*paths: str) -> list[ChatMessage]:
    """This turn's answered glob listing."""
    return [
        _msg("assistant", tool_calls=(_call("g1", "glob", pattern="**/*py*"),)),
        _msg("tool", "\n".join(paths), tool_call_id="g1"),
    ]


_LISTING = ("/w/todo/m.py", "/w/other/n.py")


def _rendered(
    write_path: str,
    read_path: str,
    write_body: str = OLD,
    read_body: str = NEW,
    listing: tuple[str, ...] | None = _LISTING,
) -> str:
    return _render_context(
        [
            _msg("user", "write it"),
            _msg(
                "assistant",
                tool_calls=(_write_tool_call("w1", write_path, write_body),),
            ),
            _msg("tool", _OPENCODE_OK, tool_call_id="w1"),
            _msg("assistant", "done"),
            _msg("user", "edit it"),
            *(_glob_turn(*listing) if listing else []),
            _msg("assistant", tool_calls=(_call("r1", "read", filePath=read_path),)),
            _msg("tool", read_body, tool_call_id="r1"),
        ]
    )


import pytest  # noqa: E402


@pytest.mark.parametrize(
    ("write_path", "read_path"),
    [
        ("todo/m.py", "/w/todo/m.py"),
        ("/w/todo/m.py", "todo/m.py"),
        ("./todo/m.py", "todo/m.py"),
        ("todo/m.py", "./todo/m.py"),
        ("todo/m.py", "todo/m.py"),
    ],
)
def test_one_file_in_two_spellings_leaves_one_block_the_later_read(
    write_path: str, read_path: str
) -> None:
    rendered = _rendered(write_path, read_path)

    assert len(_blocks(rendered, "todo/m.py")) == 1
    assert "[read " in _blocks(rendered, "todo/m.py")[0]
    assert "def new()" in rendered
    assert "def old()" not in rendered


@pytest.mark.parametrize(
    ("write_path", "read_path"),
    [
        ("todo/m.py", "/w/other/m.py"),
        ("todo/m.py", "other/m.py"),
        ("todo/m.py", "/w/Todo/m.py"),
        ("todo/m.py", "Todo/m.py"),
        ("todo/m.py", "/w/sub/todo/m.pyc"),
        ("/a/todo/m.py", "/b/todo/m.py"),
    ],
)
def test_different_files_are_never_taken_for_one(
    write_path: str, read_path: str
) -> None:
    rendered = _rendered(write_path, read_path)

    assert "[wrote " in "".join(_blocks(rendered, "todo/m.py"))
    assert "def old()" in rendered


def test_an_absolute_read_is_of_the_file_at_the_root_plus_its_relative_path() -> None:
    rendered = _render_context(
        [
            _msg("user", "write both"),
            _msg(
                "assistant",
                tool_calls=(
                    _write_tool_call("w1", "a/x.py", "A_OLD = 1\n"),
                    _write_tool_call("w2", "x.py", "X_OLD = 1\n"),
                ),
            ),
            _msg("tool", _OPENCODE_OK, tool_call_id="w1"),
            _msg("tool", _OPENCODE_OK, tool_call_id="w2"),
            _msg("assistant", "done"),
            _msg("user", "edit a/x.py"),
            *_glob_turn("/w/a/x.py", "/w/x.py"),
            _msg("assistant", tool_calls=(_call("r1", "read", filePath="/w/a/x.py"),)),
            _msg("tool", "A_NEW = 2\n", tool_call_id="r1"),
        ]
    )

    assert "A_NEW" in rendered
    assert "A_OLD" not in rendered
    assert "[wrote x.py]" in rendered
    assert "X_OLD" in rendered


def test_an_edit_call_is_not_a_read_and_supersedes_nothing() -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "tweak it"),
            _msg(
                "assistant",
                tool_calls=(
                    _call("e1", "edit", filePath="m.py", oldString="a", newString="b"),
                ),
            ),
            _msg("tool", "Edit applied", tool_call_id="e1"),
        ]
    )

    assert "[wrote m.py]" in rendered
    assert "Edit applied" not in rendered


def test_a_call_to_some_other_tool_is_not_a_read() -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "look"),
            _msg("assistant", tool_calls=(_call("v1", "view", filePath="m.py"),)),
            _msg("tool", "something else", tool_call_id="v1"),
        ]
    )

    assert "[wrote m.py]" in rendered
    assert "def old()" in rendered


def test_a_read_with_no_result_yet_supersedes_nothing() -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "edit it"),
            _msg("assistant", tool_calls=(_call("r1", "read", filePath="m.py"),)),
        ]
    )

    assert "[wrote m.py]" in rendered
    assert "def old()" in rendered


def test_in_one_message_the_later_call_is_the_latest_observation() -> None:
    write = _write_tool_call("w1", "m.py", OLD)
    read = _call("r1", "read", filePath="m.py")

    def render(first: object, second: object) -> str:
        return _render_context(
            [
                _msg("user", "go"),
                _msg("assistant", tool_calls=(first, second)),  # type: ignore[arg-type]
                _msg("tool", _OPENCODE_OK, tool_call_id="w1"),
                _msg("tool", NEW, tool_call_id="r1"),
                _msg("assistant", "done"),
                _msg("user", "next"),
            ]
        )

    assert "[read m.py]" in render(write, read)
    assert "[wrote m.py]" in render(read, write)


def test_an_edit_status_line_is_never_rendered_as_the_content_of_a_read() -> None:
    rendered = _render_context(
        [
            _msg("user", "tweak m.py"),
            _msg(
                "assistant",
                tool_calls=(
                    _call("e1", "edit", filePath="m.py", oldString="a", newString="b"),
                ),
            ),
            _msg("tool", "Edit applied", tool_call_id="e1"),
            _msg("assistant", "done"),
            _msg("user", "next"),
        ]
    )

    assert "Edit applied" not in rendered


def test_a_later_write_covers_an_earlier_read_spelled_absolutely() -> None:
    rendered = _render_context(
        [
            _msg("user", "look"),
            _msg(
                "assistant", tool_calls=(_call("r1", "read", filePath="/w/todo/m.py"),)
            ),
            _msg("tool", OLD, tool_call_id="r1"),
            _msg("assistant", tool_calls=(_write_tool_call("w1", "todo/m.py", NEW),)),
            _msg("tool", _OPENCODE_OK, tool_call_id="w1"),
            _msg("assistant", "done"),
            _msg("user", "next"),
            *_glob_turn(*_LISTING),
        ]
    )

    assert len(_blocks(rendered, "todo/m.py")) == 1
    assert "[wrote todo/m.py]" in rendered
    assert "def old()" not in rendered


# --- the root decides whether two spellings are one file (#123) --------------


@pytest.mark.parametrize(
    ("write_path", "read_path"),
    [
        ("todo/m.py", "/w/todo/m.py"),
        ("/w/todo/m.py", "todo/m.py"),
    ],
)
def test_without_a_known_root_an_absolute_and_a_relative_path_are_two_files(
    write_path: str, read_path: str
) -> None:
    rendered = _rendered(write_path, read_path, listing=None)

    assert len(_blocks(rendered, "todo/m.py")) == 2
    assert "def old()" in rendered
    assert "def new()" in rendered


def test_a_truncated_listing_gives_no_root() -> None:
    from llm_orc.web.serving.observation_order import listing_root

    cut = "assistant: [globbed py (truncated)]\n  /w/todo/m.py\n  /w/todo/n.py"

    assert listing_root(cut) == ""


def test_a_flat_root_file_is_not_the_same_name_inside_a_package() -> None:
    rendered = _rendered(
        "storage.py",
        "/w/todo/storage.py",
        listing=("/w/storage.py", "/w/todo/storage.py"),
    )

    assert "[wrote storage.py]" in rendered
    assert "[read /w/todo/storage.py]" in rendered
    assert "def old()" in rendered
    assert "def new()" in rendered


def test_a_nested_copy_of_the_path_is_not_the_file() -> None:
    rendered = _rendered(
        "todo/storage.py",
        "/w/a/todo/storage.py",
        listing=("/w/todo/storage.py", "/w/a/todo/storage.py"),
    )

    assert "[wrote todo/storage.py]" in rendered
    assert "[read /w/a/todo/storage.py]" in rendered
    assert "def old()" in rendered


def test_a_suffix_that_is_not_a_whole_segment_is_not_the_file() -> None:
    from llm_orc.web.serving.observation_order import same_file

    assert not same_file("a.py", "/w/ba.py", "/w")
    assert not same_file("/w/ba.py", "a.py", "/w")
    assert same_file("a.py", "/w/a.py", "/w")
    assert same_file("./a.py", "/w/a.py", "/w")
    assert not same_file("a.py", "/w/a.py", "")
    assert not same_file("/w/x/a.py", "/w/y/a.py", "/w")


def test_a_read_call_with_edit_shaped_arguments_supersedes_nothing() -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "tweak"),
            _msg(
                "assistant",
                tool_calls=(
                    _call("e1", "read", filePath="m.py", oldString="a", newString="b"),
                ),
            ),
            _msg("tool", "Edit applied", tool_call_id="e1"),
        ]
    )

    assert "[wrote m.py]" in rendered
    assert "Edit applied" not in rendered


@pytest.mark.parametrize("result", ["File not found: m.py", "Error: denied", "  "])
def test_a_failed_read_does_not_replace_a_written_body(result: str) -> None:
    rendered = _render_context(
        [
            _msg("user", "write m.py"),
            *_wrote("w1", OLD),
            _msg("assistant", "done"),
            _msg("user", "edit it"),
            *_read("r1", result),
        ]
    )

    assert "[wrote m.py]" in rendered
    assert "def old()" in rendered


def test_two_reads_of_one_file_in_two_spellings_leave_the_later_one() -> None:
    def render(listing: tuple[str, ...] | None) -> str:
        return _render_context(
            [
                _msg("user", "look"),
                *(_glob_turn(*listing) if listing else []),
                _msg(
                    "assistant", tool_calls=(_call("r1", "read", filePath="todo/m.py"),)
                ),
                _msg("tool", OLD, tool_call_id="r1"),
                _msg(
                    "assistant",
                    tool_calls=(_call("r2", "read", filePath="/w/todo/m.py"),),
                ),
                _msg("tool", NEW, tool_call_id="r2"),
            ]
        )

    known = render(_LISTING)
    unknown = render(None)

    assert len(_blocks(known, "todo/m.py")) == 1
    assert "def new()" in known
    assert "def old()" not in known
    assert len(_blocks(unknown, "todo/m.py")) == 2


def test_the_root_rule_matches_the_gates_on_a_table_of_listings() -> None:
    import sys
    from pathlib import Path

    from llm_orc.web.serving.observation_order import listing_root

    scripts = Path(__file__).resolve().parents[3] / ".llm-orc/scripts/agentic_serving"
    sys.path.insert(0, str(scripts))
    try:
        from _helpers import glob_listing_root as gate_root  # type: ignore
    finally:
        sys.path.remove(str(scripts))

    def listing(header: str, *paths: str) -> str:
        return "\n".join([f"assistant: [globbed {header}]", *(f"  {p}" for p in paths)])

    table = [
        listing("py", "/w/todo/a.py", "/w/other/b.py"),
        listing("py", "/w/a.py", "/w/b.py"),
        listing("py", "/w/todo/a.py", "/w/todo/b.py"),
        listing("py", "/w/todo/a.py"),
        listing("py", "todo/a.py", "other/b.py"),
        listing("py", "/a/x.py", "/b/y.py"),
        listing("py", "/w/todo/a.py", "other/b.py"),
        listing("py (failed)", "x"),
        listing("py", "/w/a.py", "/w/b.py") + "\n" + listing("py (failed)"),
        listing("py", "/old/a.py", "/old/b.py")
        + "\n"
        + listing("py", "/new/a.py", "/new/z/b.py"),
        "",
    ]
    for text in table:
        assert listing_root(text) == gate_root(text), text
