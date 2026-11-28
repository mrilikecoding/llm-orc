"""Fix-led and tests-only turns read their target's workspace imports (#182).

Any turn whose gate loads an existing file needs that file's workspace
imports in the sandbox. These turns skip the build's glob, so a listing is
requested only when the target has an import that is not standard library.
Whole turns through the real chain with scripted seats, as the sibling file.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    _OK,
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _BASH_TOOL_DEF,
    _GLOB_TOOL_DEF,
    _READ_TOOL_DEF,
    _WRITE_TOOL,
    serving_project,
)
from tests.unit.web.test_serving_workspace_imports_chain import (
    CLI,
    CLI_DONE,
    DONE_TESTS,
    SEED,
    _read_batches,
    _shipped,
)

FIX_ASKS = [
    "Update todo/cli.py to add a done command that marks a todo complete by "
    "id using TodoStore.complete.",
    "Fix the bug in todo/cli.py: add the done command. Use TodoStore.complete.",
]
CLI_TESTS = (
    "import os\nimport tempfile\n\n\n"
    "def test_list_on_an_empty_store_succeeds():\n"
    "    path = os.path.join(tempfile.mkdtemp(), 't.json')\n"
    "    assert main(['--store', path, 'list']) == 0\n"
)
CALC = "def add(a, b):\n    return a + b\n"
CALC_TESTS = "def test_add():\n    assert add(1, 2) == 3\n"
STDLIB_CLI = "import argparse\nimport json\n\n\ndef main():\n    return 0\n"


class ScriptedClient(Client):
    """A client whose glob can be made to answer something fixed."""

    def __init__(self, *args: Any, glob_answer: str | None = None, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.glob_answer = glob_answer

    def _result(self, call: dict[str, Any]) -> str:
        if call["function"]["name"] == "glob" and self.glob_answer is not None:
            return self.glob_answer
        return super()._result(call)


def _kinds(client: Client) -> list[str]:
    return [batch[0]["function"]["name"] for batch in client.batches]


def _post(client: Client, messages: list[dict[str, Any]]) -> dict[str, Any]:
    body = client.http.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": messages,
            "tools": [_WRITE_TOOL, _READ_TOOL_DEF, _GLOB_TOOL_DEF, _BASH_TOOL_DEF],
        },
    ).json()
    message: dict[str, Any] = body["choices"][0]["message"]
    return message


@pytest.mark.parametrize("ask", FIX_ASKS, ids=["update", "fix-bug"])
def test_a_fix_led_turn_reads_the_imports_then_writes_and_chains_into_the_run(
    chain: Any,  # noqa: F811
    ask: str,
) -> None:
    client = ScriptedClient(chain(tests=DONE_TESTS, code=CLI_DONE), SEED)

    final = client.ask(ask)

    assert _kinds(client) == ["read", "glob", "read", "write"], final
    reads = _read_batches(client)
    assert "todo/cli.py" in reads[0]
    assert reads[1] == ["todo/__init__.py", "todo/storage.py"]
    assert _shipped(client) == ["todo/cli.py"]
    # the write is confirmed: the fix chain delegates its run, then judges it
    written = client.last["tool_calls"]
    messages = [
        *client.messages,
        {"role": "assistant", "content": None, "tool_calls": written},
        {"role": "tool", "tool_call_id": written[0]["id"], "content": _OK},
    ]
    run = _post(client, messages)
    call = run["tool_calls"][0]
    assert json.loads(call["function"]["arguments"])["command"] == "pytest -q"
    messages += [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "1 passed in 0.01s"},
    ]
    verdict = _post(client, messages)
    assert not verdict.get("tool_calls")
    assert verdict["content"]


@pytest.mark.parametrize(
    "ask",
    ["Write tests for todo/cli.py", "Add tests for todo/cli.py in tests/test_cli.py"],
)
def test_a_tests_only_turn_reads_the_imports_and_ships_its_test_file(
    chain: Any,  # noqa: F811
    ask: str,
) -> None:
    client = ScriptedClient(chain(tests=CLI_TESTS, code=CLI), SEED)

    final = client.ask(ask)

    assert _kinds(client) == ["read", "glob", "read", "write"], final
    assert _read_batches(client)[1] == ["todo/__init__.py", "todo/storage.py"]
    assert len(_shipped(client)) == 1


def test_a_flat_tests_only_turn_with_no_workspace_imports_adds_no_pass(
    chain: Any,  # noqa: F811
) -> None:
    client = ScriptedClient(chain(tests=CALC_TESTS, code=CALC), {"calc.py": CALC})

    final = client.ask("write tests for existing calc.py")

    assert _kinds(client) == ["read", "write"]
    assert _read_batches(client) == [["calc.py"]], final


@pytest.mark.parametrize("ask", [FIX_ASKS[0], "Write tests for todo/cli.py"])
def test_a_target_that_imports_only_the_standard_library_adds_no_pass(
    chain: Any,  # noqa: F811
    ask: str,
) -> None:
    files = {**SEED, "todo/cli.py": STDLIB_CLI}
    client = ScriptedClient(chain(tests=CLI_TESTS, code=STDLIB_CLI), files)

    client.ask(ask)

    assert "glob" not in _kinds(client)
    assert len(_read_batches(client)) == 1


@pytest.mark.parametrize(
    "answer",
    ["Error: glob is not available", "x/y.py\n" * 70],
    ids=["failed", "truncated"],
)
def test_a_glob_that_fails_or_is_cut_is_asked_once_and_the_turn_goes_on(
    chain: Any,  # noqa: F811
    answer: str,
) -> None:
    client = ScriptedClient(
        chain(tests=DONE_TESTS, code=CLI_DONE), SEED, glob_answer=answer
    )

    client.ask(FIX_ASKS[0])

    assert _kinds(client).count("glob") == 1
    assert all("todo/storage.py" not in batch for batch in _read_batches(client))
    assert _kinds(client) == ["read", "glob"]
    assert not client.last.get("tool_calls")


def test_ladder_turn_7_names_its_file_and_reads_nothing_for_imports(
    chain: Any,  # noqa: F811
) -> None:
    files = {
        "todo.py": "def add(todos, text):\n    return todos + [text]\n",
        "storage.py": "def save(todos):\n    return None\n",
    }
    client = ScriptedClient(chain(tests=CALC_TESTS, code=CALC), files)

    client.ask("update todo.py to persist todos using storage.py")

    # the existing named-source rule reads both files the ask names; this
    # step adds nothing (todo.py does not import storage yet)
    assert _read_batches(client) == [["todo.py", "storage.py", "test_todo.py"]]
    assert "glob" not in _kinds(client)
