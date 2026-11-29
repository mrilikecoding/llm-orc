"""The gate checks the file the turn will write (#84).

A build that names no file is routed by classify's discovery to an existing
workspace file, and the serve writes to that routed file. These turns run
through the real chain over HTTP with scripted stand-ins for the two model
seats; the client answers the listing and the read.
"""

from __future__ import annotations

from typing import Any

from tests.unit.web.test_serving_companion_chain import (  # noqa: F401
    STORAGE,
    Client,
    chain,
)
from tests.unit.web.test_serving_ensemble_endpoint import (  # noqa: F401
    serving_project,
)

# the existing-repo probe's turn 6 shape: no file named, the package listed
ASK = (
    "Add priority support to the todo app: the CLI add command accepts "
    "--priority, and the tests cover it."
)
CLI = "def main(argv):\n    return 0\n"
CANDIDATE = CLI + "\n\ndef parse_priority(text):\n    return text or 'medium'\n"
OLD_SURFACE_ONLY = (
    "from todo.cli import main\n\ndef test_main():\n    assert main([]) == 0\n"
)
OF_THE_CHANGE = (
    "from todo.cli import parse_priority\n\n"
    "def test_default():\n    assert parse_priority('') == 'medium'\n"
)
FILES = {
    "setup.py": "",
    "todo/__init__.py": "",
    "todo/storage.py": STORAGE,
    "todo/cli.py": CLI,
    "/w/todo/cli.py": CLI,
}
LISTING = ["setup.py", "todo/__init__.py", "todo/storage.py", "todo/cli.py"]


def _turn(chain: Any, tests: str) -> tuple[Client, dict[str, Any]]:  # noqa: F811
    client = Client(chain(tests=tests, code=CANDIDATE), FILES, listing=LISTING)
    return client, client.ask(ASK)


def test_an_unnamed_build_whose_tests_pass_on_the_routed_file_is_refused(
    chain: Any,  # noqa: F811
) -> None:
    client, final = _turn(chain, OLD_SURFACE_ONLY)

    assert str(final.get("content")) == (
        "Another round needed: the tests pass on cli.py as it was before this "
        "change, so they do not test the change"
    )
    assert not final.get("tool_calls")


def test_old_surface_tests_through_solution_are_refused_too(
    chain: Any,  # noqa: F811
) -> None:
    tests = OLD_SURFACE_ONLY.replace("todo.cli", "solution")
    client, final = _turn(chain, tests)

    assert "as it was before this change" in str(final.get("content"))
    assert not final.get("tool_calls")


def test_an_unnamed_build_with_a_test_of_the_change_is_written_to_the_routed_file(
    chain: Any,  # noqa: F811
) -> None:
    client, final = _turn(chain, OF_THE_CHANGE)

    assert [(p, c.strip()) for p, c in client.writes()] == [
        ("/w/todo/cli.py", CANDIDATE.strip())
    ], final
