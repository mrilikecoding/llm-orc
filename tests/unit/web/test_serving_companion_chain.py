"""Code and tests in one turn, through the real serving chain (#123).

The real ``build-gated`` loop, ``build-round``, ``build-gated-round`` and
``build-code-round`` ensembles and the real scripts run over HTTP. Only the
two model seats (``test-writer`` and ``code-generator``) are replaced by
scripted stand-ins, small script files that print a fixed answer (an inline
echo cannot carry a backslash). The client is a scripted conversation: it
answers the glob and the reads from a dict of files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from llm_orc.web.api import v1_chat_completions
from llm_orc.web.server import create_app
from llm_orc.web.serving.serving_ensemble_caller import ServingEnsembleCaller
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    _GLOB_TOOL_DEF,
    _READ_TOOL_DEF,
    _WRITE_TOOL,
    REAL_AGENTIC_SERVING,
    serving_project,
)

PROBE_1 = (
    "In todo/storage.py, add a remove(todo_id) method to TodoStore that "
    "deletes the todo with that id and raises KeyError if there is no such "
    "todo. Add tests for it in tests/test_storage.py."
)
PROBE_3 = (
    "In todo/cli.py, add a main(argv) function that returns 0. "
    "Add tests for it in tests/test_cli.py."
)
CODE_ONLY = (
    "In todo/storage.py, add a remove(todo_id) method to TodoStore that "
    "deletes the todo with that id and raises KeyError if there is no such todo."
)

STORAGE = (
    "class TodoStore:\n"
    "    def __init__(self):\n"
    "        self.todos = {}\n\n"
    "    def add(self, todo_id, text):\n"
    "        self.todos[todo_id] = text\n"
)
STORAGE_NEW = STORAGE + (
    "\n    def remove(self, todo_id):\n"
    "        if todo_id not in self.todos:\n"
    "            raise KeyError(todo_id)\n"
    "        return self.todos.pop(todo_id)\n"
)
TEST_STORAGE = (
    "from todo.storage import TodoStore\n\n\n"
    "def test_add():\n"
    "    store = TodoStore()\n"
    "    store.add(1, 'a')\n"
    "    assert store.todos[1] == 'a'\n"
)
NEW_TESTS = (
    "def test_remove_deletes():\n"
    "    store = TodoStore()\n"
    "    store.add(1, 'a')\n"
    "    assert store.remove(1) == 'a'\n\n\n"
    "def test_remove_missing_raises():\n"
    "    store = TodoStore()\n"
    "    try:\n"
    "        store.remove(2)\n"
    "    except KeyError:\n"
    "        assert True\n"
    "    else:\n"
    "        assert False, 'expected KeyError'\n"
)
MERGED_TESTS = TEST_STORAGE.rstrip("\n") + "\n\n\n" + NEW_TESTS
CLI = "def helper():\n    return 1\n"
CLI_NEW = CLI + "\n\ndef main(argv):\n    return 0\n"
CLI_TESTS = (
    "from todo.cli import main\n\n\n"
    "def test_main_returns_zero():\n"
    "    assert main([]) == 0\n\n\n"
    "def test_main_ignores_arguments():\n"
    "    assert main(['x', 'y']) == 0\n"
)

_OK = "Wrote file successfully."
_ERR = 'Validation failed for tool "write":\n  - path: must have required properties'


def _stand_in(
    project: Path, name: str, agent: str, text: str, first: str | None = None
) -> None:
    """A model seat replaced by a script that prints ``text`` fenced; with
    ``first``, the first call answers ``first`` and every later one ``text``."""
    script = project / "scripts" / "agentic_serving" / f"scripted_{agent}.py"
    fenced = "```python\n" + text + "```"
    if first is None:
        script.write_text(f"print({fenced!r})\n")
    else:
        script.write_text(
            "import pathlib\n"
            f"seen = pathlib.Path(__file__).with_suffix('.seen')\n"
            f"if seen.exists():\n    print({fenced!r})\n"
            f"else:\n    seen.write_text('1')\n"
            f"    print({'```python' + chr(10) + first + '```'!r})\n"
        )
    (project / "ensembles" / f"{name}.yaml").write_text(
        yaml.safe_dump(
            {
                "name": name,
                "description": "scripted stand-in for a model seat",
                "agents": [
                    {"name": agent, "script": f"scripts/agentic_serving/{script.name}"}
                ],
            }
        )
    )


def install_chain(
    project: Path, tests: str, code: str, first_code: str | None = None
) -> None:
    """The real gated build chain with scripted test-writer and code writer."""
    ensembles = project / "ensembles"
    seat = yaml.safe_load((REAL_AGENTIC_SERVING / "build-gated.yaml").read_text())
    seat["name"] = "code-seat"
    seat.pop("serves", None)
    (ensembles / "code-seat.yaml").write_text(yaml.safe_dump(seat))
    for name in (
        "build-round",
        "build-gated-round",
        "build-code-round",
        "build-code-first-round",
    ):
        shutil.copy(REAL_AGENTIC_SERVING / f"{name}.yaml", ensembles / f"{name}.yaml")
    tests_seat = yaml.safe_load((REAL_AGENTIC_SERVING / "write-tests.yaml").read_text())
    tests_seat["name"] = "tests-seat"
    tests_seat.pop("serves", None)
    (ensembles / "tests-seat.yaml").write_text(yaml.safe_dump(tests_seat))
    shutil.copy(
        REAL_AGENTIC_SERVING / "write-tests-round.yaml",
        ensembles / "write-tests-round.yaml",
    )
    _stand_in(project, "test-writer", "test_writer", tests)
    # an edit of a known file runs the code-first round, whose test-writer
    # seat is the same stand-in under its own name
    variant = yaml.safe_load((ensembles / "test-writer.yaml").read_text())
    variant["name"] = "test-writer-from-candidate"
    (ensembles / "test-writer-from-candidate.yaml").write_text(yaml.safe_dump(variant))
    _stand_in(project, "code-generator", "coder", code, first_code)


@pytest.fixture
def chain(
    serving_project: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    def _make(
        tests: str = NEW_TESTS,
        code: str = STORAGE_NEW,
        first_code: str | None = None,
    ) -> TestClient:
        install_chain(serving_project, tests, code, first_code)

        def _caller() -> ServingEnsembleCaller:
            return ServingEnsembleCaller(
                project_dir=serving_project, ensemble="serving"
            )

        monkeypatch.setattr(
            v1_chat_completions, "get_serving_ensemble_caller", _caller, raising=False
        )
        return TestClient(create_app())

    return _make


class Client:
    """A scripted client: answers glob and read calls from ``files``."""

    def __init__(
        self,
        http: TestClient,
        files: dict[str, str],
        listing: list[str] | None = None,
        read_override: dict[str, str] | None = None,
        history: list[dict[str, Any]] | None = None,
        echo_path: Any = None,
    ) -> None:
        self.history = history or []
        self.echo_path = echo_path
        self.http = http
        self.files = files
        self.listing = list(files) if listing is None else listing
        self.read_override = read_override or {}
        self.batches: list[list[dict[str, Any]]] = []
        self.messages: list[dict[str, Any]] = []
        self.last: dict[str, Any] = {}

    def _result(self, call: dict[str, Any]) -> str:
        args = json.loads(call["function"]["arguments"])
        if call["function"]["name"] == "glob":
            return "\n".join(f"/w/{path}" for path in self.listing)
        path = args["filePath"]
        if path in self.read_override:
            return self.read_override[path]
        return self.files.get(path, f"File not found: {path}")

    def ask(self, task: str, max_passes: int = 6) -> dict[str, Any]:
        self.messages = [*self.history, {"role": "user", "content": task}]
        for _ in range(max_passes):
            body = self.http.post(
                "/v1/chat/completions",
                json={
                    "model": "ensemble-agent",
                    "messages": self.messages,
                    "tools": [_WRITE_TOOL, _READ_TOOL_DEF, _GLOB_TOOL_DEF],
                },
            ).json()
            self.last = body["choices"][0]["message"]
            calls = self.last.get("tool_calls") or []
            if not calls:
                return self.last
            self.batches.append(calls)
            if calls[0]["function"]["name"] == "write":
                return self.last
            self.messages.append(
                {"role": "assistant", "content": None, "tool_calls": self._echo(calls)}
            )
            for call in calls:
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": self._result(call),
                    }
                )
        raise AssertionError("the turn did not settle")

    def _echo(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The calls as the client echoes them back: some clients resolve a
        path to the spelling their own tools use."""
        if self.echo_path is None:
            return calls
        echoed = []
        for call in calls:
            arguments = json.loads(call["function"]["arguments"])
            if call["function"]["name"] == "read":
                arguments["filePath"] = self.echo_path(arguments["filePath"])
            function = {**call["function"], "arguments": json.dumps(arguments)}
            echoed.append({**call, "function": function})
        return echoed

    def writes(self) -> list[tuple[str, str]]:
        calls = self.last.get("tool_calls") or []
        parsed = [json.loads(c["function"]["arguments"]) for c in calls]
        return [(a["filePath"], a["content"]) for a in parsed]


def test_probe_1_ships_the_code_and_the_merged_test_file_in_one_message(
    chain: Any,
) -> None:
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(), files)

    final = client.ask(PROBE_1)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"], (
        final
    )
    reads = [
        json.loads(c["function"]["arguments"])["filePath"] for c in client.batches[1]
    ]
    assert reads == ["todo/storage.py", "tests/test_storage.py"]
    paths = [path for path, _ in client.writes()]
    assert paths == ["todo/storage.py", "tests/test_storage.py"]
    assert client.writes()[0][1].strip() == STORAGE_NEW.strip()
    assert client.writes()[1][1] == MERGED_TESTS


def _no_write_and_why(client: Client, final: dict[str, Any], *needles: str) -> None:
    assert not any(
        call["function"]["name"] == "write"
        for batch in client.batches
        for call in batch
    )
    reply = str(final.get("content"))
    assert "nothing was written" in reply or "Build refused" in reply, reply
    for needle in needles:
        assert needle in reply, reply


def test_probe_3_ships_a_new_standalone_test_file_absent_from_the_listing(
    chain: Any,
) -> None:
    tests = (
        "def test_main_returns_zero():\n"
        "    assert main([]) == 0\n\n\n"
        "def test_main_ignores_arguments():\n"
        "    assert main(['x', 'y']) == 0\n"
    )
    files = {"todo/cli.py": CLI}
    client = Client(chain(tests=tests, code=CLI_NEW), files)

    client.ask(PROBE_3)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"]
    (code_path, _), (tests_path, tests_content) = client.writes()
    assert (code_path, tests_path) == ("todo/cli.py", "tests/test_cli.py")
    assert tests_content == "from todo.cli import main\n" + tests
    compile(tests_content, tests_path, "exec")
    reads = [
        json.loads(c["function"]["arguments"])["filePath"] for c in client.batches[1]
    ]
    assert reads == ["todo/cli.py"]


def test_a_truncated_listing_writes_nothing(chain: Any) -> None:
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    listing = [*files, *(f"pad/m{i}.py" for i in range(60))]
    client = Client(chain(), files, listing=listing)

    final = client.ask(PROBE_1)

    _no_write_and_why(client, final, "tests/test_storage.py", "listing")


@pytest.mark.parametrize(
    "answer",
    ["x = 1\n" * 20000, "Error: permission denied"],
    ids=["oversize", "failed"],
)
def test_a_test_file_that_was_not_read_in_full_writes_nothing(
    chain: Any, answer: str
) -> None:
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(), files, read_override={"tests/test_storage.py": answer})

    final = client.ask(PROBE_1)

    _no_write_and_why(client, final, "tests/test_storage.py")


def test_a_new_test_named_like_an_existing_one_writes_nothing(chain: Any) -> None:
    tests = (
        "def test_add():\n"
        "    store = TodoStore()\n"
        "    store.add(1, 'a')\n"
        "    assert store.remove(1) == 'a'\n"
    )
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(tests=tests), files)

    final = client.ask(PROBE_1)

    _no_write_and_why(client, final, "test_add")


def test_a_name_the_accepted_tests_leave_unbound_writes_nothing(chain: Any) -> None:
    code = (
        "import datetime\n\n\n"
        + STORAGE_NEW
        + ("\n    def stamp(self):\n        return datetime.date.today()\n")
    )
    tests = (
        "def test_stamp_is_today():\n"
        "    assert TodoStore().stamp() == datetime.date.today()\n"
    )
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(tests=tests, code=code), files)

    final = client.ask(PROBE_1)

    _no_write_and_why(client, final, "datetime")


def _post(http: TestClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
    body = http.post(
        "/v1/chat/completions",
        json={
            "model": "ensemble-agent",
            "messages": messages,
            "tools": [_WRITE_TOOL, _READ_TOOL_DEF, _GLOB_TOOL_DEF],
        },
    ).json()
    message: dict[str, Any] = body["choices"][0]["message"]
    return message


def test_one_write_confirmed_and_one_refused_are_each_stated_on_their_own(
    chain: Any,
) -> None:
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(), files)
    client.ask(PROBE_1)
    calls = client.last["tool_calls"]
    messages = [
        *client.messages,
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": _OK},
        {"role": "tool", "tool_call_id": calls[1]["id"], "content": _ERR},
    ]

    reply = str(_post(client.http, messages)["content"])

    assert "Wrote todo/storage.py." in reply
    assert "Wrote tests/test_storage.py" not in reply
    assert "not confirmed for tests/test_storage.py" in reply

    later = [
        *messages,
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "what have we built so far?"},
    ]
    recap = str(_post(client.http, later)["content"])
    assert "`todo/storage.py`" in recap
    assert "tests/test_storage.py" not in recap


def test_a_code_only_ask_ships_one_write_exactly_as_before(chain: Any) -> None:
    client = Client(chain(), {"todo/storage.py": STORAGE})

    client.ask(CODE_ONLY)

    assert len(client.batches[-1]) == 1
    assert [path for path, _ in client.writes()] == ["todo/storage.py"]
    assert client.writes()[0][1].strip() == STORAGE_NEW.strip()


def test_a_tests_only_ask_ships_one_test_file_exactly_as_before(chain: Any) -> None:
    tests = (
        "def test_add_stores_text():\n"
        "    store = TodoStore()\n"
        "    store.add(1, 'a')\n"
        "    assert len(store.todos) == 1\n"
    )
    client = Client(chain(tests=tests), {"todo/storage.py": STORAGE})

    final = client.ask("write tests for todo/storage.py")

    assert len(client.batches[-1]) == 1, final
    assert [path for path, _ in client.writes()] == ["test_storage.py"], final


def test_the_held_round_ships_the_code_it_built_and_the_tests_that_ran(
    chain: Any,
) -> None:
    first = STORAGE + "\n    def remove(self, todo_id):\n        return None\n"
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(first_code=first), files)

    final = client.ask(PROBE_1)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"], (
        final
    )
    assert client.writes()[0][1].strip() == STORAGE_NEW.strip()
    assert client.writes()[1][1] == MERGED_TESTS


def test_a_rejected_companion_turn_answers_exactly_as_a_code_only_ask_does(
    chain: Any,
) -> None:
    wrong = STORAGE + "\n    def remove(self, todo_id):\n        return None\n"
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    http = chain(code=wrong)

    both = Client(http, files)
    both_reply = both.ask(PROBE_1)
    code_only = Client(http, files)
    code_only_reply = code_only.ask(CODE_ONLY)

    assert str(both_reply["content"]).startswith("Another round needed")
    assert both_reply["content"] == code_only_reply["content"]
    assert not any(
        call["function"]["name"] == "write" for batch in both.batches for call in batch
    )


def test_a_same_named_test_file_read_earlier_is_never_merged_into_the_named_one(
    chain: Any,
) -> None:
    other = "def test_other():\n    assert len([1]) == 1\n"
    earlier: list[dict[str, Any]] = [
        {"role": "user", "content": "show me other/test_storage.py"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "old1",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": '{"filePath": "other/test_storage.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "old1", "content": other},
        {"role": "assistant", "content": "Here it is."},
    ]
    files = {
        "todo/storage.py": STORAGE,
        "tests/test_storage.py": TEST_STORAGE,
        "other/test_storage.py": other,
    }
    client = Client(chain(), files, history=earlier)

    final = client.ask(PROBE_1)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"], (
        final
    )
    content = client.writes()[1][1]
    assert content == MERGED_TESTS
    assert "test_other" not in content


def test_tests_that_fail_alone_though_the_shared_run_passed_write_nothing(
    chain: Any,
) -> None:
    code = STORAGE_NEW + "\n\ndef helper(x):\n    return x\n"
    tests = (
        "def test_a():\n    helper = 1\n    assert len([helper]) == 1\n\n\n"
        "def test_b():\n    assert helper(2) == 2\n"
    )
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    client = Client(chain(tests=tests, code=code), files)

    final = client.ask(PROBE_1)

    _no_write_and_why(client, final, "on their own")


def _earlier_write(path: str, content: str) -> list[dict[str, Any]]:
    """A prior turn: the serve wrote ``path`` and the client confirmed it."""
    call = {
        "id": "old_w",
        "type": "function",
        "function": {
            "name": "write",
            "arguments": json.dumps({"filePath": path, "content": content}),
        },
    }
    return [
        {"role": "user", "content": f"write {path}"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "old_w", "content": _OK},
        {"role": "assistant", "content": "Wrote it."},
    ]


def test_the_users_edit_after_an_earlier_write_is_what_the_tests_merge_into(
    chain: Any,
) -> None:
    edited = (
        TEST_STORAGE + "\n\ndef test_users_own_addition():\n    assert len([1]) == 1\n"
    )
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": edited}
    history = _earlier_write("tests/test_storage.py", TEST_STORAGE)
    client = Client(chain(), files, history=history)

    final = client.ask(PROBE_1)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"], (
        final
    )
    content = client.writes()[1][1]
    assert "test_users_own_addition" in content
    assert content == edited.rstrip("\n") + "\n\n\n" + NEW_TESTS


def test_a_build_rests_on_the_users_edit_of_a_file_the_serve_wrote(chain: Any) -> None:
    edited = STORAGE + "\n\ndef extra_helper():\n    return 1\n"
    read_call = {
        "id": "new_r",
        "type": "function",
        "function": {
            "name": "read",
            "arguments": json.dumps({"filePath": "todo/storage.py"}),
        },
    }
    # a listing with no test file for the target: an edit asks for one
    glob_call = {
        "id": "new_g",
        "type": "function",
        "function": {"name": "glob", "arguments": json.dumps({"pattern": "**/*py*"})},
    }
    messages = [
        *_earlier_write("todo/storage.py", STORAGE),
        {"role": "user", "content": CODE_ONLY},
        {"role": "assistant", "content": None, "tool_calls": [glob_call]},
        {"role": "tool", "tool_call_id": "new_g", "content": "/w/todo/storage.py"},
        {"role": "assistant", "content": None, "tool_calls": [read_call]},
        {"role": "tool", "tool_call_id": "new_r", "content": edited},
    ]

    reply = _post(chain(), messages)

    # the scripted build drops extra_helper, which only the edit has
    assert "extra_helper" in str(reply.get("content")), reply
    assert not reply.get("tool_calls")


def test_a_truncated_fresh_read_of_a_written_test_file_writes_nothing(
    chain: Any,
) -> None:
    capped = "def test_x():\n(Output capped at 50 KB. Showing lines 1-1.)"
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": TEST_STORAGE}
    history = _earlier_write("tests/test_storage.py", TEST_STORAGE)
    client = Client(
        chain(),
        files,
        history=history,
        read_override={"tests/test_storage.py": capped},
    )

    final = client.ask(PROBE_1, max_passes=8)

    _no_write_and_why(client, final, "tests/test_storage.py")


_SPELLINGS = [
    ("todo/storage.py", "/w/todo/storage.py"),
    ("/w/todo/storage.py", "todo/storage.py"),
    ("./todo/storage.py", "todo/storage.py"),
]


def _spell(path: str, style: str) -> str:
    """``path`` the way a history or a client spells it: ``rel``, ``abs`` or
    ``dot``."""
    return {"rel": path, "abs": "/w/" + path, "dot": "./" + path}[style]


@pytest.mark.parametrize(
    ("write_style", "read_style"),
    [("rel", "abs"), ("abs", "rel"), ("dot", "rel"), ("rel", "dot")],
)
def test_a_build_rests_on_the_edit_whatever_way_the_paths_are_spelled(
    chain: Any, write_style: str, read_style: str
) -> None:
    edited = STORAGE + "\n\ndef extra_helper():\n    return 1\n"
    read_call = {
        "id": "h_r",
        "type": "function",
        "function": {
            "name": "read",
            "arguments": json.dumps(
                {"filePath": _spell("todo/storage.py", read_style)}
            ),
        },
    }
    messages = [
        *_earlier_write(_spell("todo/storage.py", write_style), STORAGE),
        {"role": "user", "content": "show me the file"},
        {"role": "assistant", "content": None, "tool_calls": [read_call]},
        {"role": "tool", "tool_call_id": "h_r", "content": edited},
        {"role": "assistant", "content": "Here."},
        {"role": "user", "content": CODE_ONLY},
        *_glob_turn("todo/storage.py", "tests/test_other.py"),
    ]

    reply = _post(chain(), messages)

    # the scripted build drops extra_helper, which only the edit has
    assert "extra_helper" in str(reply.get("content")), reply


@pytest.mark.parametrize(
    ("write_style", "read_style"),
    [("rel", "abs"), ("abs", "rel"), ("dot", "rel"), ("rel", "dot")],
)
def test_the_merge_rests_on_the_fresh_read_whatever_way_the_paths_are_spelled(
    chain: Any, write_style: str, read_style: str
) -> None:
    edited = (
        TEST_STORAGE + "\n\ndef test_users_own_addition():\n    assert len([1]) == 1\n"
    )
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": edited}
    history = _earlier_write(_spell("tests/test_storage.py", write_style), TEST_STORAGE)
    client = Client(
        chain(),
        files,
        history=history,
        echo_path=lambda path: _spell(path, read_style),
    )

    final = client.ask(PROBE_1)

    assert [c["function"]["name"] for c in client.batches[-1]] == ["write", "write"], (
        final
    )
    assert client.writes()[1][1] == edited.rstrip("\n") + "\n\n\n" + NEW_TESTS


def _glob_turn(*paths: str) -> list[dict[str, Any]]:
    """This turn's answered glob listing, absolute like a client's."""
    call = {
        "id": "g_now",
        "type": "function",
        "function": {"name": "glob", "arguments": json.dumps({"pattern": "**/*py*"})},
    }
    return [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": "g_now",
            "content": "\n".join(f"/w/{path}" for path in paths),
        },
    ]


def test_a_flat_root_file_and_a_package_file_of_one_name_stay_two_files(
    chain: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    flat = "FLAT = 1\n"
    edited = STORAGE + "\n\ndef extra_helper():\n    return 1\n"
    read_call = {
        "id": "pkg_r",
        "type": "function",
        "function": {
            "name": "read",
            "arguments": json.dumps({"filePath": "/w/todo/storage.py"}),
        },
    }
    messages = [
        *_earlier_write("storage.py", flat),
        {"role": "user", "content": CODE_ONLY},
        *_glob_turn("storage.py", "todo/storage.py"),
        {"role": "assistant", "content": None, "tool_calls": [read_call]},
        {"role": "tool", "tool_call_id": "pkg_r", "content": edited},
    ]
    seen: list[str] = []
    original = ServingEnsembleCaller._serve

    async def _spy(self: Any, task: str, conversation: str = "", **kw: Any) -> Any:
        seen.append(conversation)
        return await original(self, task, conversation, **kw)

    monkeypatch.setattr(ServingEnsembleCaller, "_serve", _spy)

    reply = _post(chain(), messages)

    assert "[wrote storage.py]" in seen[0]
    assert "FLAT = 1" in seen[0]
    assert "[read /w/todo/storage.py]" in seen[0]
    assert "extra_helper" in str(reply.get("content")), reply


def test_without_a_resolvable_root_the_merge_does_not_rest_on_stale_content(
    chain: Any,
) -> None:
    edited = (
        TEST_STORAGE + "\n\ndef test_users_own_addition():\n    assert len([1]) == 1\n"
    )
    files = {"todo/storage.py": STORAGE, "tests/test_storage.py": edited}
    history = _earlier_write("tests/test_storage.py", TEST_STORAGE)
    client = Client(
        chain(),
        files,
        listing=["tests/test_storage.py"],
        history=history,
        echo_path=lambda path: _spell(path, "abs"),
    )

    final = client.ask(PROBE_1)

    _no_write_and_why(client, final, "tests/test_storage.py")
