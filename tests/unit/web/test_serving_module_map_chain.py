"""The seats receive the module map block, once, whole turns (#119).

The real serving chain runs over HTTP as in the sibling chain tests; the two
model seats are scripted stand-ins that also write down the input they were
given, so a test can read what a seat would have been prompted with.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    CLI,
    CLI_NEW,
    PROBE_1,
    PROBE_3,
    STORAGE,
    STORAGE_NEW,
    TEST_STORAGE,
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    REAL_AGENTIC_SERVING,
    serving_project,
)
from tests.unit.web.test_serving_workspace_imports_chain import (
    CLI_DONE,
    DONE_TESTS,
    SEED,
)
from tests.unit.web.test_serving_workspace_imports_routes_chain import (
    CLI_TESTS,
    FIX_ASKS,
    ScriptedClient,
    _post,
)

HEADER = "Workspace modules and how to import each:"
REQUEST = "\n\nCurrent request: "
CALC = "def add(a, b):\n    return a + b\n"
CALC_TESTS = "def test_add():\n    assert add(1, 2) == 3\n"
TODO = "def add_todo(todos, task):\n    todos.append(task)\n"
STORAGE_FLAT = "def save_todos(todos):\n    return list(todos)\n"
STORAGE_FLAT_TESTS = "def test_save():\n    assert save_todos([1]) == [1]\n"
FLAT = {"todo.py": TODO, "calc.py": CALC, "test_calc.py": CALC_TESTS}
FLAT_BLOCK = (
    f"{HEADER}\n"
    "  storage.py (this task's file) -> from storage import <the names you test>\n"
    "  todo.py -> from todo import <names>\n"
    "  calc.py -> from calc import <names>"
)


def _recording(project: Path) -> None:
    """Make both scripted seats append the raw input they receive to a log."""
    for name in ("scripted_test_writer", "scripted_coder"):
        script = project / "scripts" / "agentic_serving" / f"{name}.py"
        script.write_text(
            "import json, pathlib, sys\n"
            "_raw = sys.stdin.read()\n"
            "with pathlib.Path(__file__).with_suffix('.log').open('a') as _f:\n"
            "    _f.write(json.dumps(_raw) + '\\n')\n" + script.read_text()
        )


def _seen(project: Path, name: str) -> list[str]:
    """The text each call to a scripted seat was given, in order."""
    log = project / "scripts" / "agentic_serving" / f"{name}.log"
    if not log.exists():
        return []
    texts = []
    for line in log.read_text().splitlines():
        raw = json.loads(line)
        texts.append(_payload_text(raw))
    return texts


def _payload_text(raw: str) -> str:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    for key in ("input_data", "input"):
        if isinstance(data, dict) and isinstance(data.get(key), str):
            # a code writer's input also carries the upstream seat's output
            return str(data[key]).split("\n\nAgent ", 1)[0]
    return raw


def _block(text: str) -> str:
    """The module map block of a seat input, or "" when there is none."""
    _, found, rest = text.partition(f"\n\n{HEADER}\n")
    if not found:
        return ""
    lines = [HEADER]
    for line in rest.splitlines():
        if not line.startswith("  "):
            break
        lines.append(line)
    return "\n".join(lines)


def _assert_one_block(project: Path, expected: str, seat: str) -> list[str]:
    texts = _seen(project, seat)
    assert texts, f"{seat} was never called"
    for text in texts:
        assert text.count(HEADER) == 1, text
        assert _block(text) == expected
    return texts


@pytest.fixture
def project(serving_project: Path) -> Path:  # noqa: F811
    return serving_project


@pytest.fixture
def recorded(serving_project: Path, chain: Any) -> Any:  # noqa: F811
    def _make(**kwargs: Any) -> Any:
        http = chain(**kwargs)
        shutil.copy(
            REAL_AGENTIC_SERVING / "re-fix.yaml",
            serving_project / "ensembles" / "re-fix.yaml",
        )
        _recording(serving_project)
        return http

    return _make


def test_a_build_turn_hands_both_seats_the_flat_workspace_map(
    recorded: Any, project: Path
) -> None:
    ask = "create storage.py with save_todos using json"
    client = Client(
        recorded(tests=STORAGE_FLAT_TESTS, code=STORAGE_FLAT), FLAT, listing=list(FLAT)
    )

    final = client.ask(ask)

    assert client.writes()[0][0] == "storage.py", final
    for seat in ("scripted_test_writer", "scripted_coder"):
        texts = _assert_one_block(project, FLAT_BLOCK, seat)
        # the requirement the gate echoes is the clean ask
        assert all(t.rsplit(REQUEST, 1)[1] == ask for t in texts)


def test_a_code_and_tests_turn_hands_both_seats_the_package_map(
    recorded: Any, project: Path
) -> None:
    expected = (
        f"{HEADER}\n"
        "  todo/cli.py (this task's file) -> "
        "from todo.cli import <the names you test>\n"
        "  todo/__init__.py -> from todo import <names>\n"
        "  calc.py -> from calc import <names>"
    )
    files = {"todo/__init__.py": "", "todo/cli.py": CLI, "calc.py": CALC}
    client = Client(
        recorded(tests="def test_x():\n    assert main([]) == 0\n", code=CLI_NEW),
        files,
    )

    client.ask(PROBE_3)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"]
    for seat in ("scripted_test_writer", "scripted_coder"):
        texts = _assert_one_block(project, expected, seat)
        assert all(t.rsplit(REQUEST, 1)[1] == PROBE_3 for t in texts)


def test_a_fix_led_turn_hands_both_seats_the_map(recorded: Any, project: Path) -> None:
    expected = (
        f"{HEADER}\n"
        "  todo/cli.py (this task's file) -> "
        "from todo.cli import <the names you test>\n"
        "  todo/storage.py -> from todo.storage import <names>\n"
        "  todo/__init__.py -> from todo import <names>"
    )
    client = ScriptedClient(recorded(tests=DONE_TESTS, code=CLI_DONE), SEED)

    client.ask(FIX_ASKS[0])

    for seat in ("scripted_test_writer", "scripted_coder"):
        texts = _assert_one_block(project, expected, seat)
        assert all(t.rsplit(REQUEST, 1)[1] == FIX_ASKS[0] for t in texts)


def test_a_tests_only_turn_hands_the_tests_writer_the_module_under_test(
    recorded: Any, project: Path
) -> None:
    expected = (
        f"{HEADER}\n"
        "  todo/cli.py -> from todo.cli import <names>\n"
        "  todo/storage.py -> from todo.storage import <names>\n"
        "  todo/__init__.py -> from todo import <names>"
    )
    client = ScriptedClient(recorded(tests=CLI_TESTS, code=CLI), SEED)

    client.ask("Write tests for todo/cli.py")

    _assert_one_block(project, expected, "scripted_test_writer")


def test_a_rejected_round_carries_one_block_into_the_next(
    recorded: Any, project: Path
) -> None:
    first = STORAGE + "\n    def remove(self, todo_id):\n        return None\n"
    files = {
        "todo/__init__.py": "",
        "todo/storage.py": STORAGE,
        "tests/test_storage.py": TEST_STORAGE,
    }
    client = Client(recorded(first_code=first), files)

    final = client.ask(PROBE_1)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"], (
        final
    )
    coder = _seen(project, "scripted_coder")
    assert len(coder) >= 2, "round 1 was not rejected"
    assert "[Previous round rejected" in coder[-1]
    for text in coder:
        assert text.count(HEADER) == 1
    assert _block(coder[0]) == _block(coder[-1])
    assert coder[-1].startswith(coder[0].rsplit(REQUEST, 1)[0])
    assert client.writes()[0][1].strip() == STORAGE_NEW.strip()


def test_a_fix_chain_resumed_after_the_write_carries_one_block(
    recorded: Any, project: Path
) -> None:
    client = ScriptedClient(recorded(tests=DONE_TESTS, code=CLI_DONE), SEED)
    client.ask(FIX_ASKS[0])
    written = client.last["tool_calls"]
    ok = "Wrote file successfully."
    messages = [
        *client.messages,
        {"role": "assistant", "content": None, "tool_calls": written},
        {"role": "tool", "tool_call_id": written[0]["id"], "content": ok},
    ]
    run = _post(client, messages)
    call = run["tool_calls"][0]
    messages += [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": ("F....\ntodo/cli.py:2: TypeError\n1 failed, 4 passed in 0.01s"),
        },
    ]

    _post(client, messages)

    # the fix pass and the re-fix pass each saw exactly one block
    texts = _seen(project, "scripted_coder")
    assert len(texts) >= 2, "the resumed pass did not reach the code writer"
    for text in texts:
        assert text.count(HEADER) == 1


@pytest.mark.parametrize(
    "ask",
    [
        "explain todo.py",
        "what does calc.py do?",
        "what was the first thing you built?",
    ],
)
def test_turns_that_write_no_code_never_reach_a_seat_with_a_block(
    recorded: Any, project: Path, ask: str
) -> None:
    client = Client(recorded(tests=CALC_TESTS, code=CALC), FLAT)

    client.ask(ask)

    assert _seen(project, "scripted_coder") == []
    assert _seen(project, "scripted_test_writer") == []


def test_a_workspace_with_no_seen_package_gives_the_seats_the_plain_input(
    recorded: Any, project: Path
) -> None:
    """No `todo/__init__.py` in the listing: the serve cannot tell that
    `todo.cli` imports, so no line is true and no block is sent."""
    client = Client(
        recorded(tests="def test_x():\n    assert main([]) == 0\n", code=CLI_NEW),
        {"todo/cli.py": CLI},
    )

    client.ask(PROBE_3)

    for seat in ("scripted_test_writer", "scripted_coder"):
        texts = _seen(project, seat)
        assert texts
        assert all(HEADER not in text for text in texts)
