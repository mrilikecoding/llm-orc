"""On an edit the round's tests must fail against the file as it was (#84).

The whole fix-led turn through the real chain over HTTP, with scripted
stand-ins for the two model seats. Round 1's tests only call what ledger.py
already did, so they pass on the file as it was and the round is refused;
the retry runs the test-writer again with the note and no held tests, and
round 2's tests check the fix, so it is accepted and written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_project,
)

PRIOR = "def balance(entries):\n    return sum(entries)\n"
FIXED = (
    "def balance(entries):\n"
    "    if not entries:\n"
    "        raise ValueError('no entries')\n"
    "    return sum(entries)\n"
)
OLD_TESTS = (
    "from ledger import balance\n\n"
    "def test_balance():\n    assert balance([3, 4]) == 7\n"
)
NEW_TESTS = (
    "import pytest\n"
    "from ledger import balance\n\n"
    "def test_balance():\n    assert balance([3, 4]) == 7\n\n"
    "def test_empty_raises():\n"
    "    with pytest.raises(ValueError):\n"
    "        balance([])\n"
)
ASK = "fix the bug in ledger.py: an empty list must raise ValueError"


def _install_seats(project: Path) -> None:
    scripts = project / "scripts" / "agentic_serving"
    log = project / "tw.log"
    fence = "```python\n{}```"
    (scripts / "scripted_test_writer.py").write_text(
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "text = sys.stdin.read()\n"
        "log.open('a').write(json.dumps(text) + '\\n')\n"
        "asked = 'Regenerate the tests: they pass on ledger.py as it was' in text\n"
        f"new, old = {fence.format(NEW_TESTS)!r}, {fence.format(OLD_TESTS)!r}\n"
        "print(new if asked else old)\n"
    )
    (scripts / "scripted_coder.py").write_text(
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(project / 'cw.log')!r})\n"
        "log.open('a').write(json.dumps(sys.stdin.read()) + '\\n')\n"
        f"print({fence.format(FIXED)!r})\n"
    )


def _inputs(project: Path, name: str) -> list[str]:
    log = project / name
    lines = log.read_text().splitlines() if log.exists() else []
    return [json.loads(line) for line in lines]


def test_an_edit_whose_tests_pass_on_the_prior_is_retried_with_new_tests(
    chain: Any,  # noqa: F811
    serving_project: Path,  # noqa: F811
) -> None:
    http = chain(tests=OLD_TESTS, code=FIXED)
    _install_seats(serving_project)
    client = Client(http, {"ledger.py": PRIOR})

    final = client.ask(ASK)

    writer_inputs = _inputs(serving_project, "tw.log")
    assert len(writer_inputs) == 2, final
    assert "Previous round rejected" not in writer_inputs[0]
    retry = writer_inputs[1]
    assert (
        "Previous round rejected: the tests pass on ledger.py as it was before "
        "this change, so they do not test the change."
    ) in retry
    assert (
        "Regenerate the tests: they pass on ledger.py as it was. Write tests "
        "that call what the request adds or changes in ledger.py and check "
        "what it returns or does.]"
    ) in retry
    assert "HELD TESTS" not in retry
    assert all("HELD TESTS" not in c for c in _inputs(serving_project, "cw.log"))
    assert [(p, c.strip()) for p, c in client.writes()] == [
        ("ledger.py", FIXED.strip())
    ], final


def test_an_edit_whose_regenerated_tests_still_pass_on_the_prior_ends_refused(
    chain: Any,  # noqa: F811
    serving_project: Path,  # noqa: F811
) -> None:
    http = chain(tests=OLD_TESTS, code=FIXED)
    _install_seats(serving_project)
    script = serving_project / "scripts" / "agentic_serving" / "scripted_test_writer.py"
    script.write_text(script.read_text().replace("asked = ", "asked = False and "))
    client = Client(http, {"ledger.py": PRIOR})

    final = client.ask(ASK)

    reply = str(final.get("content"))
    assert reply.startswith("Another round needed: the tests pass on ledger.py")
    assert "/" not in reply
    assert not final.get("tool_calls")
    assert len(_inputs(serving_project, "tw.log")) == 2


def test_a_build_that_leaves_the_file_as_it_was_says_so_to_the_client(
    chain: Any,  # noqa: F811
) -> None:
    http = chain(tests=OLD_TESTS, code=PRIOR)
    client = Client(http, {"ledger.py": PRIOR})

    final = client.ask(ASK)

    assert str(final.get("content")) == (
        "Another round needed: the build left ledger.py exactly as it was, "
        "so there is no change to accept"
    )
    assert not final.get("tool_calls")


# --- B1: a target the rendering could not show is read first --------------

_CAPTURES = Path(__file__).resolve().parents[1] / "serving" / "edit_gate_captures"
_OK = "Wrote file successfully."


def _sized(body: str, size: int) -> str:
    out = body + "\n"
    index = 0
    while len(out) < size:
        out += f"\n# padding line {index:04d} to bring the file to its size\n"
        index += 1
    return out


def _earlier_write(call_id: str, path: str, content: str) -> list[dict[str, Any]]:
    call = {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "write",
            "arguments": json.dumps({"filePath": path, "content": content}),
        },
    }
    return [
        {"role": "user", "content": f"write {path}"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "content": _OK},
        {"role": "assistant", "content": "Wrote it."},
    ]


def test_an_edit_target_the_rendering_dropped_is_read_and_its_prior_known(
    chain: Any,  # noqa: F811
) -> None:
    # the reviewer's B1 scenario: storage.py and todo.py written two turns
    # back, about 1,950 characters each, then five questions; the shipped
    # todo.py defines save_todos/load_todos to call themselves, and the
    # tests call only add_todo, which the file already had
    storage = _sized((_CAPTURES / "ladder3_storage.txt").read_text(), 1950)
    prior = _sized((_CAPTURES / "ladder3_prior.txt").read_text(), 1950)
    history = _earlier_write("w1", "storage.py", storage) + _earlier_write(
        "w2", "todo.py", prior
    )
    for index in range(5):
        history += [
            {"role": "user", "content": f"what is {index} plus {index}?"},
            {"role": "assistant", "content": f"It is {2 * index}."},
        ]
    tests = (
        "from todo import add_todo\n\n"
        "def test_add():\n    todos = []\n    add_todo(todos, 'a')\n"
        "    assert todos == ['a']\n"
    )
    shipped = (_CAPTURES / "ladder3_shipped.txt").read_text()
    client = Client(
        chain(tests=tests, code=shipped),
        {"todo.py": prior, "storage.py": storage},
        history=history,
    )

    final = client.ask("update todo.py to persist todos using storage.py")

    reads = [
        json.loads(call["function"]["arguments"])["filePath"]
        for batch in client.batches
        for call in batch
        if call["function"]["name"] == "read"
    ]
    assert reads.count("todo.py") == 1
    assert str(final.get("content")) == (
        "Another round needed: the tests pass on todo.py as it was before this "
        "change, so they do not test the change"
    )
    assert not final.get("tool_calls")
