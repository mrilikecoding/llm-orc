"""The ``companion_tests`` node: the accepted round's tests become the tests
file of a build-then-tests ask (#123, design point 3).

The node works on the tests the executor echoed (the bytes that ran). It
makes them standalone, then either hands them over as a new file or merges
them into the existing test file the ask named. Any problem refuses the whole
turn with a reason; nothing here ever ships code alone.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llm_orc.web.serving.serving_ensemble_caller import _render_glob_block

REPO = Path(__file__).resolve().parents[3]
NODE = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "companion_tests.py"

ASK = (
    "In todo/storage.py, add a remove(todo_id) method to TodoStore. "
    "Add tests for it in tests/test_storage.py."
)
CODE = (
    "class TodoStore:\n"
    "    def __init__(self):\n"
    "        self.todos = {}\n\n"
    "    def remove(self, todo_id):\n"
    "        del self.todos[todo_id]\n\n\n"
    "def helper():\n"
    "    return 1\n"
)
TESTS = (
    "import pytest\n\n\n"
    "def test_remove_missing():\n"
    "    store = TodoStore()\n"
    "    with pytest.raises(KeyError):\n"
    "        store.remove(1)\n"
)
EXISTING = (
    '"""Tests for the store."""\n'
    "import os\n"
    "from todo.storage import TodoStore\n\n\n"
    "def test_old():\n"
    "    assert TodoStore() is not None\n"
)


def _listing(*paths: str, extra: int = 0) -> str:
    raw = "\n".join(f"/w/{p}" for p in paths)
    raw += "".join(f"\n/w/pad/m{i}.py" for i in range(extra))
    return _render_glob_block("**/*py*", raw)


def _run(
    tests: str = TESTS,
    code: str = CODE,
    workspace: dict[str, str] | None = None,
    listing: str | None = None,
    accept: bool = True,
    ask: str = ASK,
    target_path: str = "todo/storage.py",
) -> dict[str, Any]:
    context = _listing("todo/storage.py") if listing is None else listing
    deps = {
        "gather": {
            "response": json.dumps(
                {
                    "requirement": ask,
                    "workspace": workspace or {},
                    "target_path": target_path,
                }
            )
        },
        "executor": {"response": json.dumps({"tests": tests, "code": code})},
        "accept_gate": {"response": json.dumps({"accept": accept})},
    }
    payload = {
        "input_data": f"{context}\n\nCurrent request: {ask}",
        "dependencies": deps,
    }
    out = subprocess.run(
        [sys.executable, str(NODE)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_a_new_file_gets_one_import_line_for_the_names_the_code_supplied() -> None:
    result = _run()

    assert result["refused"] == ""
    assert result["tests_file"] == "tests/test_storage.py"
    assert result["content"] == "from todo.storage import TodoStore\n" + TESTS
    ast.parse(result["content"])


def test_names_the_tests_bind_themselves_are_not_imported() -> None:
    tests = (
        "from todo.storage import TodoStore\n\n\n"
        "def test_a():\n    assert TodoStore() is not None\n"
    )

    result = _run(tests=tests)

    assert result["content"] == tests


def test_a_name_nothing_binds_refuses_naming_it() -> None:
    tests = "def test_a():\n    assert frobnicate(1)\n"

    result = _run(tests=tests)

    assert result["content"] == ""
    assert "frobnicate" in result["refused"]


def test_a_name_only_the_code_imports_refuses() -> None:
    code = "import datetime\n\n\ndef f():\n    return datetime.date.today()\n"
    tests = "def test_f():\n    assert datetime.date.today()\n"

    result = _run(tests=tests, code=code)

    assert "datetime" in result["refused"]


def test_an_existing_file_keeps_its_bytes_and_gains_imports_and_the_new_tests() -> None:
    result = _run(workspace={"tests/test_storage.py": EXISTING})

    assert result["refused"] == ""
    assert result["content"] == (
        '"""Tests for the store."""\n'
        "import os\n"
        "from todo.storage import TodoStore\n"
        "import pytest\n\n\n"
        "def test_old():\n"
        "    assert TodoStore() is not None\n\n\n"
        "def test_remove_missing():\n"
        "    store = TodoStore()\n"
        "    with pytest.raises(KeyError):\n"
        "        store.remove(1)\n"
    )


def test_an_import_the_file_already_has_is_not_added_twice() -> None:
    tests = (
        "import os\n"
        "from todo.storage import TodoStore\n\n\n"
        "def test_new():\n    assert os and TodoStore()\n"
    )

    result = _run(tests=tests, workspace={"tests/test_storage.py": EXISTING})

    assert result["content"].count("import os") == 1
    assert result["content"].count("from todo.storage import TodoStore") == 1
    assert result["content"].endswith(
        "def test_new():\n    assert os and TodoStore()\n"
    )


def test_a_new_test_named_like_an_existing_one_refuses() -> None:
    tests = "def test_old():\n    assert 1\n"

    result = _run(tests=tests, workspace={"tests/test_storage.py": EXISTING})

    assert result["content"] == ""
    assert "test_old" in result["refused"]


def test_a_new_import_that_rebinds_an_existing_name_refuses() -> None:
    existing = "from other import TodoStore\n\n\ndef test_old():\n    assert 1\n"

    result = _run(workspace={"tests/test_storage.py": existing})

    assert "TodoStore" in result["refused"]


def test_an_existing_file_that_does_not_parse_refuses() -> None:
    result = _run(workspace={"tests/test_storage.py": "def test_old(:\n"})

    assert "tests/test_storage.py" in result["refused"]
    assert result["content"] == ""


def test_an_existing_file_without_imports_takes_them_after_its_docstring() -> None:
    existing = '"""Docs."""\n\n\ndef test_old():\n    assert 1\n'

    result = _run(workspace={"tests/test_storage.py": existing})

    assert result["content"].startswith(
        '"""Docs."""\nfrom todo.storage import TodoStore\nimport pytest\n'
    )
    ast.parse(result["content"])


def test_the_test_file_missing_from_the_workspace_needs_a_complete_listing() -> None:
    for listing in (
        _listing("todo/storage.py", extra=60),
        "assistant: [globbed ? (failed)] pattern echo did not match",
        "",
    ):
        result = _run(listing=listing)

        assert result["content"] == "", listing
        assert "tests/test_storage.py" in result["refused"], listing


def test_a_listing_that_shows_an_unread_test_file_refuses() -> None:
    result = _run(listing=_listing("todo/storage.py", "tests/test_storage.py"))

    assert result["content"] == ""
    assert "tests/test_storage.py" in result["refused"]


def test_a_rejected_round_adds_no_tests_and_no_refusal() -> None:
    result = _run(accept=False)

    assert result["content"] == ""
    assert result["refused"] == ""


def test_an_ask_that_names_no_test_file_is_not_a_companion_turn() -> None:
    result = _run(ask="In todo/storage.py add remove(). Add tests for it.")

    assert result["companion"] is False
    assert result["content"] == ""
    assert result["refused"] == ""


@pytest.mark.parametrize("tests", ["", "   \n", "def test_a(:\n"])
def test_unusable_echoed_tests_refuse(tests: str) -> None:
    assert _run(tests=tests)["refused"] != ""


# --- the file that ships is the file that ran (#123) -------------------------


def _fails_alone(tests: str, code: str, module: str = "todo/storage.py") -> bool:
    """Run ``tests`` as a plain script's module, the way a fresh interpreter
    would: its own namespace, the candidate only reachable through import."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / module
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code)
        (Path(tmp) / "t_alone.py").write_text(
            tests
            + "\nfor _n, _f in list(globals().items()):\n"
            + "    if _n.startswith('test_'):\n        _f()\n"
        )
        done = subprocess.run(
            [sys.executable, "t_alone.py"], cwd=tmp, capture_output=True
        )
        return done.returncode != 0


_FUTURE_TESTS = (
    "from __future__ import annotations\n\n\n"
    "def test_helper():\n    assert helper() == 1\n"
)


def test_the_import_line_goes_after_future_imports_a_docstring_and_a_shebang() -> None:
    tests = (
        "#!/usr/bin/env python\n"
        '"""Docs."""\n'
        "from __future__ import annotations\n\n\n"
        "def test_helper():\n    assert helper() == 1\n"
    )

    result = _run(tests=tests)

    assert result["refused"] == ""
    lines = result["content"].splitlines()
    assert lines.index("from todo.storage import helper") > lines.index(
        "from __future__ import annotations"
    )
    assert not _fails_alone(result["content"], CODE)


def test_a_candidate_name_that_is_also_a_builtin_is_imported_from_the_candidate() -> (
    None
):
    code = "def filter(items):\n    return [i for i in items if i > 1]\n"
    tests = "def test_filter():\n    assert filter([1, 2, 3]) == [2, 3]\n"

    result = _run(tests=tests, code=code)

    assert result["refused"] == ""
    assert "from todo.storage import filter" in result["content"]


def test_tests_that_fail_when_run_alone_are_refused_not_shipped() -> None:
    rebind = (
        "def test_a():\n    remove = 1\n    assert remove == 1\n\n\n"
        "def test_b():\n    assert remove(2) == 2\n"
    )
    code = CODE + "\n\ndef remove(x):\n    return x\n"

    result = _run(tests=rebind, code=code)

    assert _fails_alone(rebind, code)
    assert result["content"] == ""
    assert "on their own" in result["refused"]


def test_the_standalone_run_is_what_refuses_a_file_that_fails_alone() -> None:
    # a __future__ import placed AFTER another statement is a SyntaxError
    # once an import line lands above it; the run (or the parse) must refuse
    bad = (
        "import os\nfrom __future__ import annotations\n\n\n"
        "def test_h():\n    assert helper() == 1\n"
    )

    result = _run(tests=bad)

    assert result["content"] == ""
    assert result["refused"] != ""


@pytest.mark.parametrize("target", ["todo/class.py", "hello.js", "todo/readme.md"])
def test_a_target_that_cannot_be_imported_refuses(target: str) -> None:
    result = _run(target_path=target)

    assert result["content"] == ""
    assert "cannot be imported" in result["refused"]


def test_module_dunders_are_not_unbound_names() -> None:
    tests = (
        "def test_dunders():\n"
        "    assert __name__ is not None\n"
        "    assert __doc__ is None or __doc__\n"
    )

    assert _run(tests=tests)["refused"] == ""


def test_a_same_named_file_in_another_directory_is_not_the_existing_one() -> None:
    result = _run(workspace={"other/test_storage.py": EXISTING})

    assert result["refused"] == ""
    assert result["content"] == "from todo.storage import TodoStore\n" + TESTS


def test_a_same_named_file_listed_elsewhere_settles_nothing_and_refuses() -> None:
    listing = _listing("todo/storage.py", "other/test_storage.py")

    result = _run(listing=listing, workspace={"other/test_storage.py": EXISTING})

    assert result["content"] == ""
    assert "tests/test_storage.py" in result["refused"]


def test_a_longer_path_ending_in_the_named_one_is_not_the_existing_file() -> None:
    workspace = {
        "a/tests/test_storage.py": EXISTING,
        "vendor/pkg/tests/test_storage.py": EXISTING,
    }

    result = _run(workspace=workspace)

    assert result["refused"] == ""
    assert result["content"] == "from todo.storage import TodoStore\n" + TESTS


def test_a_name_defined_inside_a_block_of_the_existing_file_still_clashes() -> None:
    existing = (
        "import sys\n\n\nif sys.platform:\n    def test_remove_missing():\n"
        "        assert 1\n"
    )

    result = _run(workspace={"tests/test_storage.py": existing})

    assert result["content"] == ""
    assert "test_remove_missing" in result["refused"]


def test_an_existing_file_with_a_shebang_takes_imports_below_it() -> None:
    existing = "#!/usr/bin/env python\n\n\ndef test_old():\n    assert 1\n"

    result = _run(workspace={"tests/test_storage.py": existing})

    assert result["content"].startswith("#!/usr/bin/env python\n")
    ast.parse(result["content"])


def test_a_retry_note_naming_other_files_does_not_end_the_companion_turn() -> None:
    note = (
        "\n\n[Previous round rejected: tests did not pass. Executor report: "
        "test_x: AssertionError at: assert other.py and helper.py. Regenerate.]"
    )

    result = _run(ask=ASK + note)

    assert result["refused"] == ""
    assert result["content"] != ""


def test_a_standalone_tests_file_using_tmp_path_passes_the_run_and_ships() -> None:
    tests = (
        "def test_store_next_to_a_file(tmp_path):\n"
        "    target = tmp_path / 't.json'\n"
        "    target.write_text('[]')\n"
        "    assert len(TodoStore().todos) == 0 and target.read_text() == '[]'\n"
    )

    result = _run(tests=tests)

    assert result["refused"] == ""
    assert "def test_store_next_to_a_file(tmp_path)" in result["content"]


def test_a_fixture_the_gate_does_not_provide_refuses() -> None:
    tests = "def test_x(monkeypatch):\n    assert TodoStore() is not None\n"

    result = _run(tests=tests)

    assert result["content"] == ""
    assert "monkeypatch" in result["refused"]


# --- merge fidelity and fail-closed edges (#123) ----------------------------

_FUTURE_NEW = (
    "from __future__ import annotations\n\n\n"
    "def test_remove_missing():\n"
    "    store = TodoStore()\n"
    "    assert len(store.todos) == 0\n"
)


def test_a_future_import_the_existing_file_lacks_refuses_the_merge() -> None:
    result = _run(tests=_FUTURE_NEW, workspace={"tests/test_storage.py": EXISTING})

    assert result["content"] == ""
    assert "__future__" in result["refused"]


def test_a_future_import_the_existing_file_already_has_merges() -> None:
    existing = "from __future__ import annotations\n\n\ndef test_old():\n    assert 1\n"

    result = _run(tests=_FUTURE_NEW, workspace={"tests/test_storage.py": existing})

    assert result["refused"] == ""
    assert result["content"].count("from __future__") == 1


def test_a_listing_entry_differing_only_in_case_settles_nothing() -> None:
    listing = _listing("todo/storage.py", "Tests/Test_Storage.py")

    result = _run(listing=listing)

    assert result["content"] == ""
    assert "tests/test_storage.py" in result["refused"]


def test_the_existing_files_line_endings_survive_the_merge() -> None:
    existing = EXISTING.replace("\n", "\r\n")

    result = _run(workspace={"tests/test_storage.py": existing})

    content = result["content"]
    assert content.startswith(existing.rstrip("\r\n").split("\r\n")[0] + "\r\n")
    assert "\n" not in content.replace("\r\n", "")
    assert "def test_old():\r\n    assert TodoStore() is not None\r\n" in content


def test_a_walrus_at_module_scope_binds_a_name_that_clashes() -> None:
    existing = "if (test_remove_missing := 1):\n    pass\n"

    result = _run(workspace={"tests/test_storage.py": existing})

    assert result["content"] == ""
    assert "test_remove_missing" in result["refused"]


def test_a_global_assigned_in_a_function_binds_a_name_that_clashes() -> None:
    existing = (
        "def setup():\n    global test_remove_missing\n    test_remove_missing = 1\n"
    )

    result = _run(workspace={"tests/test_storage.py": existing})

    assert result["content"] == ""
    assert "test_remove_missing" in result["refused"]


def test_import_os_and_import_os_path_are_the_same_binding() -> None:
    new = "import os.path\n\n\ndef test_p():\n    assert os.path.sep\n"
    old = "import os\n\n\ndef test_old():\n    assert os.sep\n"

    forward = _run(tests=new, workspace={"tests/test_storage.py": old})
    back = _run(
        tests="import os\n\n\ndef test_p():\n    assert os.sep\n",
        workspace={
            "tests/test_storage.py": "import os.path\n\n\ndef test_o():\n    assert 1\n"
        },
    )

    assert forward["refused"] == ""
    assert "import os.path" in forward["content"]
    assert back["refused"] == ""


def test_import_os_as_something_else_still_rebinds() -> None:
    new = "import sys as os\n\n\ndef test_p():\n    assert os.path\n"
    old = "import os\n\n\ndef test_old():\n    assert os.sep\n"

    result = _run(tests=new, workspace={"tests/test_storage.py": old})

    assert "os" in result["refused"]


def test_import_os_path_as_os_rebinds_the_name() -> None:
    new = "import os.path as os\n\n\ndef test_p():\n    assert os.sep\n"
    old = "import os\n\n\ndef test_old():\n    assert os.sep\n"

    result = _run(tests=new, workspace={"tests/test_storage.py": old})

    assert "os" in result["refused"]


def test_a_file_with_mixed_endings_keeps_each_line_and_adds_in_the_majority_one() -> (
    None
):
    existing = (
        "import os\r\nfrom todo.storage import TodoStore\n\n\n"
        "def test_old():\n    assert os\n    assert TodoStore()\n"
    )

    result = _run(workspace={"tests/test_storage.py": existing})

    content = result["content"]
    assert content.startswith("import os\r\nfrom todo.storage import TodoStore\n")
    assert "def test_old():\n    assert os\n    assert TodoStore()\n" in content
    assert "import pytest\n" in content
    assert "import pytest\r\n" not in content
    assert "\r" not in content.split("def test_remove_missing")[1]


def test_a_mostly_crlf_file_gets_crlf_for_the_lines_added() -> None:
    existing = EXISTING.replace("\n", "\r\n")

    content = _run(workspace={"tests/test_storage.py": existing})["content"]

    assert "import pytest\r\n" in content
    assert "\n" not in content.replace("\r\n", "")


def test_import_os_plain_beside_an_existing_import_os_path_as_os_refuses() -> None:
    new = "import os\n\n\ndef test_p():\n    assert os.sep\n"
    old = "import os.path as os\n\n\ndef test_old():\n    assert os.sep\n"

    result = _run(tests=new, workspace={"tests/test_storage.py": old})

    assert "os" in result["refused"]
    assert result["content"] == ""


def test_a_file_with_old_style_line_endings_is_not_merged() -> None:
    existing = EXISTING.replace("\n", "\r")

    result = _run(workspace={"tests/test_storage.py": existing})

    assert result["content"] == ""
    assert "line endings" in result["refused"]


def test_companion_tests_that_share_state_are_refused() -> None:
    """Each test passes alone and they fail together: the standalone file is
    run once as a whole, like the tests-only deliverable."""
    shared_code = (
        "class TodoStore:\n"
        "    todos = {}\n\n"
        "    def add(self, key):\n"
        "        self.todos[key] = key\n"
        "        return len(self.todos)\n"
    )
    tests = (
        "def test_first_add():\n"
        '    assert TodoStore().add("a") == 1\n\n\n'
        "def test_second_add():\n"
        '    assert TodoStore().add("b") == 1\n'
    )
    result = _run(tests=tests, code=shared_code)

    assert result["content"] == ""
    assert "fail when the file runs as a whole" in result["refused"]
    assert "test_second_add" in result["refused"]


def test_companion_tests_with_no_whole_file_verdict_are_not_blamed_on_the_tests() -> (
    None
):
    """A workspace conftest that cannot import stops pytest before any test
    runs: still refused, but not as tests that interfere."""
    result = _run(workspace={"conftest.py": "import no_such_module_xyz\n"})

    assert result["content"] == ""
    assert "could not be run as a whole" in result["refused"]
    assert "fail when the file runs as a whole" not in result["refused"]


def test_companion_tests_that_share_state_beside_an_async_test_are_the_limit() -> None:
    """KNOWN LIMIT: a file with any async test is not run whole, on this
    route too."""
    shared_code = (
        "class TodoStore:\n"
        "    todos = {}\n\n"
        "    def add(self, key):\n"
        "        self.todos[key] = key\n"
        "        return len(self.todos)\n"
    )
    tests = (
        "import asyncio\n\n\n"
        "def test_first_add():\n"
        '    assert TodoStore().add("a") == 1\n\n\n'
        "def test_second_add():\n"
        '    assert TodoStore().add("b") == 1\n\n\n'
        "async def test_waits():\n"
        "    await asyncio.sleep(0)\n"
    )
    result = _run(tests=tests, code=shared_code)

    assert result["refused"] == ""
    assert result["content"] != ""
