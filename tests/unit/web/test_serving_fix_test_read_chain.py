"""A fix on a package target reads the test file the listing shows (#182).

Whole fix-led turns through the real chain over HTTP, with the two model
seats scripted (the stand-ins of the existing-tests chain test). The package
target imports a workspace module, so the import step puts a listing in
view; rung 1.5 then reads ``tests/test_storage.py`` instead of the bare name.
"""

from __future__ import annotations

import json
from typing import Any

from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    Client,
    _earlier_write,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_project,
)
from tests.unit.web.test_serving_existing_tests_spec_chain import (  # noqa: F401
    Seats,
    _earlier_read,
    _make,
    seats,
)

INIT = 'VERSION = "1"\n'
STORE = (
    "from todo import VERSION\n\n\n"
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
RED_TESTS = (
    "from todo.storage import TodoStore\n\n\n"
    "def test_save_writes_the_items(tmp_path):\n"
    "    store = TodoStore(tmp_path / 't.txt')\n"
    "    store.add('a')\n"
    "    store.save()\n"
    "    assert (tmp_path / 't.txt').read_text() == 'a'\n"
)
GREEN_TESTS = "def test_nothing():\n    assert True\n"
ASK = "Fix the bug in todo/storage.py: save is missing."
FILES = {
    "todo/__init__.py": INIT,
    "todo/storage.py": STORE,
    "tests/test_storage.py": RED_TESTS,
}


def _read_batches(client: Client) -> list[list[str]]:
    batches = [
        [
            json.loads(c["function"]["arguments"])["filePath"]
            for c in batch
            if c["function"]["name"] == "read"
        ]
        for batch in client.batches
    ]
    return [batch for batch in batches if batch]


def _kinds(client: Client) -> list[str]:
    return [batch[0]["function"]["name"] for batch in client.batches]


def test_a_package_fix_reads_the_listed_test_file_and_holds_it_as_the_spec(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    client = Client(_make(chain, seats, [STORE_FIXED]), FILES)

    final = client.ask(ASK)

    assert _kinds(client) == ["read", "glob", "read", "write"], final
    assert _read_batches(client)[0] == ["todo/storage.py", "test_storage.py"]
    assert _read_batches(client)[1] == ["todo/__init__.py", "tests/test_storage.py"]
    assert seats.test_writer_calls() == 0
    assert "def test_save_writes_the_items" in seats.code_writer_inputs()[0]
    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final


def test_a_failed_read_of_the_listed_path_is_one_attempt_and_the_turn_goes_on(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    files = {k: v for k, v in FILES.items() if k != "tests/test_storage.py"}
    client = Client(_make(chain, seats, [STORE_FIXED]), files, listing=[*files, *FILES])

    client.ask(ASK)

    flat = [path for batch in _read_batches(client) for path in batch]
    assert flat.count("tests/test_storage.py") == 1
    assert flat.count("test_storage.py") == 1
    assert seats.test_writer_calls() == 1


def test_a_listed_test_file_read_in_an_earlier_turn_is_read_again(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    client = Client(
        _make(chain, seats, [STORE_FIXED]),
        FILES,
        history=_earlier_read("tests/test_storage.py", GREEN_TESTS),
    )

    final = client.ask(ASK)

    assert _read_batches(client)[1] == ["todo/__init__.py", "tests/test_storage.py"]
    assert seats.test_writer_calls() == 0
    assert [p for p, _ in client.writes()] == ["todo/storage.py"], final


def test_a_listed_test_file_written_earlier_is_still_read_this_turn(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    client = Client(
        _make(chain, seats, [STORE_FIXED]),
        FILES,
        history=_earlier_write("tests/test_storage.py", GREEN_TESTS),
    )

    client.ask(ASK)

    assert "tests/test_storage.py" in _read_batches(client)[1]
    assert seats.test_writer_calls() == 0


def test_a_flat_layout_with_a_listing_reads_the_same_files_as_without_one(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    buggy = "import requests\n\n\ndef scale(values, factor):\n    return values\n"
    tests = "def test_scale():\n    assert True\n"
    files = {"buggy.py": buggy, "test_buggy.py": tests}
    client = Client(_make(chain, seats, [buggy]), files)

    client.ask("fix the bug in buggy.py")

    assert _read_batches(client)[0] == ["buggy.py", "test_buggy.py"]
    flat = [path for batch in _read_batches(client) for path in batch]
    assert flat.count("test_buggy.py") == 1
    assert not any(path.startswith("tests/") for path in flat)


def test_a_root_test_file_of_another_project_is_not_the_spec(
    chain: Any,  # noqa: F811
    seats: Seats,  # noqa: F811
) -> None:
    code = (
        "from a import VERSION\n\n\n"
        "def scale(values, factor):\n"
        "    return [v * factor for v in values]\n"
    )
    # the prior raises on empty input, so the stand-in test-writer's
    # scale([], 2) == [] fails on it and passes on the fix (#84)
    prior = code.replace(
        "    return [v",
        "    if not values:\n        raise ValueError('no values')\n    return [v",
    )
    files = {
        "a/__init__.py": INIT,
        "a/x.py": prior,
        "b/x.py": "def other():\n    return 1\n",
        "tests/test_x.py": "def test_f():\n    assert 1 == 2\n",
    }
    client = Client(_make(chain, seats, [code]), files)

    final = client.ask("Fix the bug in a/x.py: scale mishandles empty input.")

    assert "tests/test_x.py" in [p for b in _read_batches(client) for p in b]
    assert seats.test_writer_calls() == 1
    assert "HELD TESTS" not in seats.code_writer_inputs()[0]
    assert [p for p, _ in client.writes()] == ["a/x.py"], final
