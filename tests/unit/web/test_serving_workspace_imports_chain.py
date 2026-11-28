"""A build reads the workspace modules its target imports (#182), end to end.

The real ``build-gated`` loop and the real scripts run over HTTP; only the two
model seats are scripted stand-ins (the fixtures of the companion chain test).
The client answers the glob and the reads from the probe seed repo's real
files (``docs/plans/2026-09-11-daily-driver-probe/seed-repo.tgz``).
"""

from __future__ import annotations

import json
from typing import Any

from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_project,
)

STORAGE = '''"""JSON-backed todo storage."""

from __future__ import annotations

import json
from pathlib import Path


class TodoStore:
    """Persist todos as a list of dicts in a JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _load(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, todos: list[dict]) -> None:
        self.path.write_text(json.dumps(todos, indent=2), encoding="utf-8")

    def add(self, text: str) -> dict:
        todos = self._load()
        todo = {"id": len(todos) + 1, "text": text, "done": False}
        todos.append(todo)
        self._save(todos)
        return todo

    def list(self) -> list[dict]:
        return self._load()

    def complete(self, todo_id: int) -> dict:
        todos = self._load()
        for todo in todos:
            if todo["id"] == todo_id:
                todo["done"] = True
                self._save(todos)
                return todo
        raise KeyError(todo_id)
'''
CLI = '''"""Command-line interface for the todo store."""

from __future__ import annotations

import argparse
import sys

from todo.storage import TodoStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="todo")
    parser.add_argument("--store", default="todos.json")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("text")
    sub.add_parser("list")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = TodoStore(args.store)
    if args.command == "add":
        todo = store.add(args.text)
        print(f"added #{todo['id']}: {todo['text']}")
    elif args.command == "list":
        for todo in store.list():
            mark = "x" if todo["done"] else " "
            print(f"[{mark}] #{todo['id']} {todo['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
CLI_DONE = CLI.replace(
    '    sub.add_parser("list")\n',
    '    sub.add_parser("list")\n'
    '    done = sub.add_parser("done")\n'
    '    done.add_argument("todo_id", type=int)\n',
).replace(
    "    return 0\n\n\nif __name__",
    '    elif args.command == "done":\n'
    "        store.complete(args.todo_id)\n"
    "    return 0\n\n\nif __name__",
)
TEST_STORAGE = (
    "from todo.storage import TodoStore\n\n\n"
    "def test_add(tmp_path):\n"
    "    store = TodoStore(tmp_path / 't.json')\n"
    "    assert store.add('a')['id'] == 1\n"
)
INIT = ""
SEED = {
    "todo/__init__.py": INIT,
    "todo/cli.py": CLI,
    "todo/storage.py": STORAGE,
    "tests/test_storage.py": TEST_STORAGE,
}
# The test file names TodoStore itself: the standalone file must not lean on
# the candidate's namespace for anything but what the candidate defines.
DONE_TESTS = (
    "import os\nimport tempfile\n\n"
    "from todo.storage import TodoStore\n\n\n"
    "def test_done_marks_the_todo_complete():\n"
    "    path = os.path.join(tempfile.mkdtemp(), 't.json')\n"
    "    TodoStore(path).add('x')\n"
    "    assert main(['--store', path, 'done', '1']) == 0\n"
    "    assert TodoStore(path).list()[0]['done'] is True\n"
)
ASK = (
    "In todo/cli.py, add a 'done' command to the CLI that marks a todo "
    "complete by id using TodoStore.complete."
)
PROBE_3 = ASK + " Add tests for it in tests/test_cli.py."


def _read_batches(client: Client) -> list[list[str]]:
    return [
        [json.loads(c["function"]["arguments"])["filePath"] for c in batch]
        for batch in client.batches
        if batch[0]["function"]["name"] == "read"
    ]


def _shipped(client: Client) -> list[str]:
    return [path for path, _ in client.writes()]


def test_the_build_reads_the_module_its_target_imports_and_the_turn_ships(
    chain: Any,  # noqa: F811
) -> None:
    client = Client(chain(tests=DONE_TESTS, code=CLI_DONE), SEED)

    final = client.ask(ASK)

    assert _read_batches(client) == [
        ["todo/cli.py"],
        ["todo/__init__.py", "todo/storage.py"],
    ]
    assert _shipped(client) == ["todo/cli.py"], final
    assert "from todo.storage import TodoStore" in client.writes()[0][1]


def test_a_module_the_listing_does_not_show_is_never_requested(chain: Any) -> None:  # noqa: F811
    files = {**SEED, "todo/cli.py": "import json\nimport requests\n" + CLI_DONE}
    del files["todo/storage.py"]
    client = Client(
        chain(
            tests=DONE_TESTS,
            code=CLI_DONE.replace("from todo.storage", "import json\n# "),
        ),
        files,
    )

    client.ask(ASK)

    assert _read_batches(client)[0] == ["todo/cli.py"]
    assert "todo/storage.py" not in [p for b in _read_batches(client) for p in b]


def test_a_read_that_comes_back_failed_is_not_asked_for_again(chain: Any) -> None:  # noqa: F811
    client = Client(
        chain(tests=DONE_TESTS, code=CLI_DONE),
        SEED,
        read_override={"todo/storage.py": "Error: nope"},
    )

    client.ask(ASK)

    reads = [p for batch in _read_batches(client) for p in batch]
    assert reads.count("todo/storage.py") == 1
    assert len(_read_batches(client)) == 2
    assert "tool_calls" not in client.last, client.last


def test_an_empty_read_is_not_asked_for_again(chain: Any) -> None:  # noqa: F811
    client = Client(
        chain(tests=DONE_TESTS, code=CLI_DONE),
        SEED,
        read_override={"todo/storage.py": ""},
    )

    client.ask(ASK)

    assert len(_read_batches(client)) == 2


def test_a_truncated_listing_adds_no_import_read_and_the_build_goes_ahead(
    chain: Any,  # noqa: F811
) -> None:
    listing = [*SEED, *(f"pad/m{i}.py" for i in range(60))]
    client = Client(chain(tests=DONE_TESTS, code=CLI_DONE), SEED, listing=listing)

    client.ask(ASK)

    assert _read_batches(client) == [["todo/cli.py"]]
    assert str(client.last["content"]).startswith("Another round needed")
    assert _shipped(client) == []


def test_a_package_init_the_target_relies_on_is_read_with_the_module(
    chain: Any,  # noqa: F811
) -> None:
    files = {**SEED, "todo/__init__.py": 'VERSION = "1"\n'}
    withs = "from todo import VERSION\nfrom todo.storage import TodoStore"
    files["todo/cli.py"] = CLI.replace("from todo.storage import TodoStore", withs)
    code = CLI_DONE.replace("from todo.storage import TodoStore", withs)
    client = Client(chain(tests=DONE_TESTS, code=code), files)

    client.ask(ASK)

    assert _read_batches(client)[1] == ["todo/__init__.py", "todo/storage.py"]
    assert _shipped(client) == ["todo/cli.py"]


def test_probe_3_ships_the_code_and_a_standalone_test_file(chain: Any) -> None:  # noqa: F811
    client = Client(chain(tests=DONE_TESTS, code=CLI_DONE), SEED)

    final = client.ask(PROBE_3)

    assert _shipped(client) == ["todo/cli.py", "tests/test_cli.py"], final
    assert "from todo.cli import main" in client.writes()[1][1]
    reads = _read_batches(client)
    assert reads[0] == ["todo/cli.py"]
    assert "todo/storage.py" in reads[1]


def test_the_import_reads_join_the_batch_of_the_test_file_read(chain: Any) -> None:  # noqa: F811
    files = {**SEED, "tests/test_cli.py": "def test_x():\n    assert True\n"}
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "show me todo/cli.py"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "old1",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": '{"filePath": "todo/cli.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "old1", "content": CLI},
        {"role": "assistant", "content": "Here it is."},
    ]
    client = Client(chain(tests=DONE_TESTS, code=CLI_DONE), files, history=history)

    client.ask(PROBE_3)

    first = _read_batches(client)[0]
    assert first.index("tests/test_cli.py") < first.index("todo/storage.py")


def test_more_than_eight_imports_are_read_in_one_bounded_batch(
    chain: Any,  # noqa: F811
) -> None:
    names = [f"m{i}" for i in range(12)]
    app = (
        "".join(f"import {name}\n" for name in names) + "\n\ndef run():\n    return 1\n"
    )
    files = {
        "app.py": app,
        **{f"{name}.py": f"VALUE = {i}\n" for i, name in enumerate(names)},
    }
    tests = "def test_run():\n    assert run() == 1\n"
    client = Client(chain(tests=tests, code=app), files)

    client.ask("In app.py, add a function run that returns 1.")

    reads = _read_batches(client)
    assert reads[0] == ["app.py"]
    assert reads[1] == [f"m{i}.py" for i in range(8)]
    assert len(reads) == 2
    assert str(client.last["content"]).startswith("Another round needed")
