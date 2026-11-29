"""On a fix, the workspace's own failing test is the spec (#182).

Whole fix-led turns through the real chain over HTTP, with scripted
stand-ins for the two model seats. The test-writer stand-in records every
call, and the code-writer stand-in records the input it was given and answers
from a list (the last answer repeats), so each test can say what the seats
saw as well as what the turn replied.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.serving.test_serving_existing_tests_verbatim import (
    CASES as VERBATIM_CASES,
)
from tests.unit.serving.test_serving_existing_tests_verbatim import (
    real_pytest_passes,
)
from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    Client,
    _earlier_write,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_project,
)

BUGGY = "def scale(values, factor):\n    return [v * factor for v in values]\n"
BUGGY_FIXED = (
    "def scale(values, factor):\n"
    "    if not values:\n"
    '        raise ValueError("no values")\n'
    "    return [v * factor for v in values]\n"
)
TEST_BUGGY = (
    "import pytest\n\n"
    "from buggy import scale\n\n\n"
    "def test_scale_basic():\n"
    "    assert scale([1, 2], 2) == [2, 4]\n\n\n"
    "def test_scale_empty_raises():\n"
    '    with pytest.raises(ValueError, match="no values"):\n'
    "        scale([], 2)\n"
)
INVENTED = "def test_scale_empty():\n    assert scale([], 2) == []\n"
ASK = "fix the bug in buggy.py"


class Seats:
    """Recording stand-ins for the two model seats of one project."""

    def __init__(self, project: Path) -> None:
        self.project = project

    def install(self, codes: list[str], invented: str = INVENTED) -> None:
        scripts = self.project / "scripts" / "agentic_serving"
        (scripts / "scripted_test_writer.py").write_text(
            "import pathlib\n"
            f"log = pathlib.Path({str(self.project / 'tw.log')!r})\n"
            "log.open('a').write('called\\n')\n"
            f"print({'```python' + chr(10) + invented + '```'!r})\n"
        )
        (scripts / "scripted_coder.py").write_text(
            "import json, pathlib, sys\n"
            f"log = pathlib.Path({str(self.project / 'cw.log')!r})\n"
            f"codes = {codes!r}\n"
            "seen = log.read_text().splitlines() if log.exists() else []\n"
            "log.open('a').write(json.dumps(sys.stdin.read()) + '\\n')\n"
            "code = codes[min(len(seen), len(codes) - 1)]\n"
            "print('```python\\n' + code + '```')\n"
        )

    def test_writer_calls(self) -> int:
        log = self.project / "tw.log"
        return len(log.read_text().splitlines()) if log.exists() else 0

    def code_writer_inputs(self) -> list[str]:
        log = self.project / "cw.log"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def seats(serving_project: Path) -> Seats:  # noqa: F811
    return Seats(serving_project)


def _make(
    chain: Any,  # noqa: F811
    seats: Seats,
    codes: list[str],
    invented: str = INVENTED,
) -> Any:
    http = chain(tests=invented, code=codes[0])
    seats.install(codes, invented)
    return http


def test_a_red_test_in_the_workspace_is_the_spec_and_a_fix_is_accepted(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY})

    final = client.ask(ASK)

    assert seats.test_writer_calls() == 0
    given = seats.code_writer_inputs()
    assert len(given) == 1
    assert "def test_scale_empty_raises" in given[0]
    assert "HELD TESTS" in given[0]
    assert "no values" in given[0]
    assert [(p, c.strip()) for p, c in client.writes()] == [
        ("buggy.py", BUGGY_FIXED.strip())
    ], final


def _no_write(client: Client) -> bool:
    return not any(
        call["function"]["name"] == "write"
        for batch in client.batches
        for call in batch
    )


def test_a_candidate_that_leaves_the_bug_is_rejected_with_the_tests_failure(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BUGGY])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY})

    final = client.ask(ASK)

    reply = str(final.get("content"))
    assert reply.startswith("Another round needed"), reply
    assert "test_scale_empty_raises" in reply
    assert _no_write(client)
    assert seats.test_writer_calls() == 0


def test_the_second_round_holds_the_existing_tests_again(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BUGGY, BUGGY_FIXED])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY})

    final = client.ask(ASK)

    given = seats.code_writer_inputs()
    assert len(given) == 2
    assert all("def test_scale_empty_raises" in text for text in given)
    assert "HELD TESTS" in given[1]
    assert seats.test_writer_calls() == 0
    assert [p for p, _ in client.writes()] == ["buggy.py"], final


MIXED_TESTS = (
    "from buggy import scale\n\n\n"
    "def test_scale_basic():\n"
    "    assert scale([1, 2], 2) == [2, 4]\n\n\n"
    "def test_scale_empty_is_none():\n"
    "    assert scale([], 2) is None\n"
)
BREAKS_BASIC = (
    "def scale(values, factor):\n"
    "    return None if not values else [0 for _ in values]\n"
)


def test_a_fix_that_breaks_a_passing_test_is_rejected_with_that_test(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BREAKS_BASIC])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": MIXED_TESTS})

    final = client.ask(ASK)

    given = seats.code_writer_inputs()
    assert "def test_scale_basic" in given[0]
    assert "def test_scale_empty_is_none" in given[0]
    reply = str(final.get("content"))
    assert reply.startswith("Another round needed"), reply
    assert "test_scale_basic" in reply
    assert _no_write(client)


UNRELATED = "def test_unrelated():\n    assert 1 == 2\n"


def test_a_red_test_that_never_imports_the_target_is_not_the_spec(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": UNRELATED})

    client.ask(ASK)

    # a file that is not about the target is not held: today's path, with
    # generated tests (the refusal this case used to end in is gone)
    assert seats.test_writer_calls() == 1
    assert "HELD TESTS" not in seats.code_writer_inputs()[0]


GREEN_TESTS = TEST_BUGGY.replace(
    'with pytest.raises(ValueError, match="no values"):\n        scale([], 2)',
    "assert scale([], 2) == []",
)
NEEDS_CAPSYS = "def test_prints(capsys):\n    assert capsys is not None\n"
BROKEN_SYNTAX = "def test_x(:\n    pass\n"
MISSING_IMPORT = (
    "from nowhere_in_view import thing\n\n\ndef test_x():\n    assert thing\n"
)


@pytest.mark.parametrize(
    "files",
    [
        {"buggy.py": BUGGY},
        {"buggy.py": BUGGY, "test_buggy.py": GREEN_TESTS},
        {"buggy.py": BUGGY, "test_buggy.py": NEEDS_CAPSYS},
        {"buggy.py": BUGGY, "test_buggy.py": BROKEN_SYNTAX},
        {"buggy.py": BUGGY, "test_buggy.py": MISSING_IMPORT},
    ],
    ids=["absent", "all-green", "fixture", "syntax", "import"],
)
def test_without_a_runnable_red_test_the_turn_takes_todays_path(
    chain: Any,  # noqa: F811
    seats: Seats,
    files: dict[str, str],
) -> None:
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(http, files)

    client.ask(ASK)

    assert seats.test_writer_calls() == 1
    assert "HELD TESTS" not in seats.code_writer_inputs()[0]


@pytest.mark.parametrize(
    "answer",
    ["x = 1\n" * 20000, "Error: permission denied"],
    ids=["oversize", "failed"],
)
def test_a_test_file_not_read_in_full_takes_todays_path(
    chain: Any,  # noqa: F811
    seats: Seats,
    answer: str,
) -> None:
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(
        http,
        {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY},
        read_override={"test_buggy.py": answer},
    )

    client.ask(ASK)

    assert seats.test_writer_calls() == 1


@pytest.mark.parametrize(
    "ask", ["add a halve function to buggy.py", "write tests for buggy.py"]
)
def test_build_and_tests_only_turns_ignore_a_red_test_file(
    chain: Any,  # noqa: F811
    seats: Seats,
    ask: str,
) -> None:
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY})

    client.ask(ask)

    assert seats.test_writer_calls() >= 1
    assert all("HELD TESTS" not in t for t in seats.code_writer_inputs()[:1])


def test_the_replies_name_no_absolute_path(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BUGGY])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY})

    reply = str(client.ask(ASK).get("content"))

    assert "/w/" not in reply
    assert str(seats.project) not in reply
    assert len(reply) < 1500


STORE = (
    "class TodoStore:\n"
    "    def __init__(self, path):\n"
    "        self.path = path\n"
    "        self.items = []\n\n"
    "    def add(self, text):\n"
    "        self.items.append(text)\n"
)
STORE_FIXED = STORE + (
    "\n    def save(self):\n        self.path.write_text(','.join(self.items))\n"
)
STORE_TESTS = (
    "from todo.storage import TodoStore\n\n\n"
    "def test_save_writes_the_items(tmp_path):\n"
    "    store = TodoStore(tmp_path / 't.txt')\n"
    "    store.add('a')\n"
    "    store.save()\n"
    "    assert (tmp_path / 't.txt').read_text() == 'a'\n"
)


def test_a_package_target_with_a_red_test_under_tests_works_the_same(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [STORE_FIXED])
    client = Client(
        http,
        {"todo/storage.py": STORE},
        history=_earlier_write("tests/test_storage.py", STORE_TESTS),
    )

    final = client.ask("fix the bug in todo/storage.py")

    assert seats.test_writer_calls() == 0
    assert "def test_save_writes_the_items" in seats.code_writer_inputs()[0]
    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final


@pytest.mark.parametrize(
    "case",
    [c for c in VERBATIM_CASES if c[0] in ("undefined-name", "must-not-raise")],
    ids=lambda c: c[0],
)
def test_a_candidate_that_fails_the_users_file_is_never_accepted(
    chain: Any,  # noqa: F811
    seats: Seats,
    tmp_path: Path,
    case: tuple[str, str, str, dict[str, str]],
) -> None:
    _name, tests, target, extra = case
    assert not real_pytest_passes(tmp_path, tests, target, extra)
    http = _make(chain, seats, [target])
    files = {"buggy.py": target, "test_buggy.py": tests, **extra}
    history = [m for n, b in extra.items() for m in _earlier_write(n, b)]
    client = Client(http, files, history=history)

    final = client.ask(ASK)

    assert str(final.get("content")).startswith("Another round needed")
    assert _no_write(client)
    assert seats.test_writer_calls() == 0


def _earlier_read(path: str, content: str) -> list[dict[str, Any]]:
    """A prior turn in which the client read ``path``."""
    call = {
        "id": "old_r",
        "type": "function",
        "function": {"name": "read", "arguments": json.dumps({"filePath": path})},
    }
    return [
        {"role": "user", "content": f"show me {path}"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "old_r", "content": content},
        {"role": "assistant", "content": "Here it is."},
    ]


def test_a_test_file_read_in_an_earlier_turn_is_read_again_before_it_is_held(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    # the user fixed the red test between turns: the old view must not be the spec
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(
        http,
        {"buggy.py": BUGGY, "test_buggy.py": GREEN_TESTS},
        history=_earlier_read("test_buggy.py", TEST_BUGGY),
    )

    client.ask(ASK)

    reads = [
        json.loads(c["function"]["arguments"])["filePath"]
        for batch in client.batches
        for c in batch
        if c["function"]["name"] == "read"
    ]
    assert "test_buggy.py" in reads
    assert seats.test_writer_calls() == 1
    assert "HELD TESTS" not in seats.code_writer_inputs()[0]


def test_a_test_file_read_again_this_turn_is_the_spec_with_its_current_bytes(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(
        http,
        {"buggy.py": BUGGY, "test_buggy.py": TEST_BUGGY},
        history=_earlier_read("test_buggy.py", GREEN_TESTS),
    )

    final = client.ask(ASK)

    assert seats.test_writer_calls() == 0
    assert "def test_scale_empty_raises" in seats.code_writer_inputs()[0]
    assert [p for p, _ in client.writes()] == ["buggy.py"], final


@pytest.mark.parametrize(
    "case",
    [c for c in VERBATIM_CASES if c[0] in ("star-import", "bare-assert")],
    ids=lambda c: c[0],
)
def test_a_shape_the_gate_does_not_judge_takes_todays_path(
    chain: Any,  # noqa: F811
    seats: Seats,
    case: tuple[str, str, str, dict[str, str]],
) -> None:
    _name, tests, target, extra = case
    # a real change and a test of it, so round 1 is accepted (#84)
    changed = target + "\n\ndef double(values):\n    return scale(values, 2)\n"
    invented = "def test_double():\n    assert double([1]) == [2]\n"
    http = _make(chain, seats, [changed], invented)
    files = {"buggy.py": target, "test_buggy.py": tests, **extra}
    history = [m for n, b in extra.items() for m in _earlier_write(n, b)]

    client = Client(http, files, history=history)
    client.ask(ASK)

    assert seats.test_writer_calls() == 1
    assert "HELD TESTS" not in seats.code_writer_inputs()[0]
    assert [path for path, _ in client.writes()] == ["buggy.py"]


RAISES_ANYTHING = (
    "import pytest\n\nimport buggy\n\n\n"
    "def test_scale_empty_raises():\n"
    "    with pytest.raises(Exception):\n"
    "        buggy.scale([], 2)\n"
)


def test_a_raises_exception_test_is_a_known_wrong_refusal_of_a_correct_fix(
    chain: Any,  # noqa: F811
    seats: Seats,
) -> None:
    # With the candidate removed, buggy.scale is an AttributeError, which
    # raises(Exception) accepts: the participation control then says the
    # tests never exercise the deliverable. Pinned so a change is deliberate.
    http = _make(chain, seats, [BUGGY_FIXED])
    client = Client(http, {"buggy.py": BUGGY, "test_buggy.py": RAISES_ANYTHING})

    final = client.ask(ASK)

    reply = str(final.get("content"))
    assert reply.startswith("Another round needed"), reply
    assert "never exercise" in reply
    assert _no_write(client)
    assert seats.test_writer_calls() == 0
