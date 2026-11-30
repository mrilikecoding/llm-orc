"""A generated test file is run once more as a whole before it ships.

The accept gate runs each test in its own process, so tests that share
module-level state pass one by one and fail when the file runs as a whole.
Captured twice live (2026-11-29): a ``todos`` list in the workspace module,
three tests that each add to it. The file shipped and was red in the
workspace. These pins drive the real chain of scripts (gather, probe, prune,
executor, whole_file, judge, accept_gate, envelope) and assert on the
envelope.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"

TODO = (
    "todos = []\n"
    "\n"
    "def add_todo(item):\n"
    "    todos.append(item)\n"
    "    return todos\n"
    "\n"
    "def complete_todo(index):\n"
    "    if 0 <= index < len(todos):\n"
    '        todos[index] = todos[index] + " (done)"\n'
    "    else:\n"
    '        raise IndexError("Todo index out of range")\n'
)
# the shipped file of the second capture
CAPTURED = (
    "from todo import add_todo, complete_todo\n"
    "def test_add_todo():\n"
    '    assert add_todo("Buy milk") == ["Buy milk"]\n'
    '    assert add_todo("Walk dog") == ["Buy milk", "Walk dog"]\n'
    "\n"
    "def test_complete_todo_invalid_index():\n"
    '    add_todo("Buy milk")\n'
    "    try:\n"
    "        complete_todo(1)\n"
    '        assert False, "expected IndexError"\n'
    "    except IndexError:\n"
    "        pass\n"
    "\n"
    "def test_complete_todo_negative_index():\n"
    '    add_todo("Buy milk")\n'
    "    try:\n"
    "        complete_todo(-1)\n"
    '        assert False, "expected IndexError"\n'
    "    except IndexError:\n"
    "        pass\n"
)
REASON = "the tests pass one at a time and fail when the file runs as a whole"
NOT_RUN = "the tests file could not be run as a whole"


def _node(script: str, deps: dict[str, Any], input_data: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"dependencies": deps}
    if input_data:
        payload["input_data"] = input_data
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _dep(value: Any) -> dict[str, str]:
    return {"response": value if isinstance(value, str) else json.dumps(value)}


def _context(workspace: dict[str, str], ask: str) -> str:
    blocks = ""
    for path, body in workspace.items():
        indented = "\n".join(f"  {line}" if line else "" for line in body.splitlines())
        blocks += f"assistant: [read {path}]\n{indented}\n\n"
    return f"{blocks}\nCurrent request: {ask}"


def _chain(tests: str, workspace: dict[str, str]) -> dict[str, Any]:
    """The write-tests-round tail with every node real."""
    writer = json.dumps(
        {
            "ensemble": "test-writer",
            "status": "completed",
            "results": {"out": {"response": tests, "status": "success"}},
        }
    )
    ask = "write tests for existing todo.py"
    gather = _node(
        "tests_gather.py",
        {"test_writer": _dep(writer)},
        input_data=_context(workspace, ask),
    )
    probe = _node("accept_executor.py", {"gather": _dep(gather)})
    prune = _node("tests_prune.py", {"gather": _dep(gather), "probe": _dep(probe)})
    executor = _node("accept_executor.py", {"prune": _dep(prune)})
    whole = _node(
        "whole_file_run.py", {"prune": _dep(prune), "executor": _dep(executor)}
    )
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    gate = _node(
        "accept_gate.py",
        {"executor": _dep(executor), "judge": _dep(judge), "whole_file": _dep(whole)},
    )
    envelope = _node(
        "tests_envelope.py",
        {
            "prune": _dep(prune),
            "executor": _dep(executor),
            "accept_gate": _dep(gate),
            "whole_file": _dep(whole),
        },
        input_data=ask,
    )
    return {
        "executor": executor,
        "whole": whole,
        "gate": gate,
        "envelope": envelope,
    }


def test_tests_that_share_module_state_are_refused_with_the_reason() -> None:
    chain = _chain(CAPTURED, {"todo.py": TODO})
    gate = chain["gate"]

    assert chain["executor"]["tests_pass"] is True
    assert gate["accept"] is False
    assert gate["reason"].startswith(f"{REASON}: ")
    assert "test_complete_todo_invalid_index" in gate["reason"]
    assert chain["envelope"]["diagnostics"]["accept"] is False


STORE = (
    "items = []\n\ndef double(x):\n    return x * 2\n\n"
    "def push(x):\n    items.append(x)\n    return len(items)\n"
)
# the first capture's shape: three tests push onto one module-level list and
# each expects to be first; two of them fail together when the file runs whole
SHARED = (
    "from store import double, push\n"
    "def test_double_two():\n    assert double(2) == 4\n"
    "def test_double_three():\n    assert double(3) == 6\n"
    'def test_push_a():\n    assert push("a") == 1\n'
    'def test_push_b():\n    assert push("b") == 1\n'
    'def test_push_c():\n    assert push("c") == 1\n'
)
INDEPENDENT = (
    "from store import double\n"
    "def test_double_two():\n    assert double(2) == 4\n"
    "def test_double_three():\n    assert double(3) == 6\n"
)


def test_five_tests_on_a_shared_list_where_two_fail_together_are_refused() -> None:
    chain = _chain(SHARED, {"store.py": STORE})
    reason = chain["gate"]["reason"]

    assert chain["executor"]["tests_pass"] is True
    assert chain["gate"]["accept"] is False
    assert "test_push_b" in reason
    assert "test_push_c" in reason
    assert "2 failed, 3 passed" in reason


def test_independent_tests_ship_byte_identical_to_what_the_executor_ran() -> None:
    chain = _chain(INDEPENDENT, {"store.py": STORE})
    diag = chain["envelope"]["diagnostics"]

    assert diag["accept"] is True, diag
    assert chain["whole"]["whole_file_pass"] is True
    assert chain["envelope"]["primary"] == chain["executor"]["tests"]
    assert "tests_dropped" not in diag


def test_a_suite_using_tmp_path_and_pytest_raises_is_accepted() -> None:
    suite = (
        "import pytest\n"
        "from store import double\n"
        "def test_writes_a_file(tmp_path):\n"
        '    target = tmp_path / "out.txt"\n'
        "    target.write_text(str(double(4)))\n"
        '    assert target.read_text() == "8"\n'
        "def test_bad_operand_raises():\n"
        "    with pytest.raises(TypeError):\n"
        "        double(None)\n"
    )
    chain = _chain(suite, {"store.py": STORE})

    assert chain["envelope"]["diagnostics"]["accept"] is True, chain["gate"]
    assert chain["whole"]["whole_file_ran"] is True


def test_an_async_only_suite_is_not_run_whole_and_not_refused_for_it() -> None:
    """Plain pytest fails an ``async def`` test, which the per-test runner
    drives; refusing the file for that would be the wrong reason."""
    suite = (
        "import asyncio\n"
        "from store import double\n"
        "async def test_double_waits():\n"
        "    await asyncio.sleep(0)\n"
        "    assert double(2) == 4\n"
    )
    chain = _chain(suite, {"store.py": STORE})

    assert chain["whole"] == {"whole_file_ran": False, "whole_file_skipped": "async"}
    assert chain["envelope"]["diagnostics"]["accept"] is True


def test_the_whole_file_report_names_no_path() -> None:
    chain = _chain(SHARED, {"store.py": STORE})
    report = chain["whole"]["whole_file_report"]

    assert report
    assert "/" not in report
    assert "\\" not in report
    assert "test_generated_whole_file" not in report


def test_a_round_refused_for_the_whole_file_run_tells_the_writer_why() -> None:
    chain = _chain(SHARED, {"store.py": STORE})
    retry = chain["envelope"]["diagnostics"]["retry_input"]

    assert REASON in retry
    assert "test_push_b" in retry
    assert "the tests interfere with each other" in retry


def test_a_round_that_dropped_a_test_and_then_fails_whole_is_refused() -> None:
    invented = (
        "def test_double_rejects_text():\n"
        "    try:\n        double('a')\n"
        '        assert False, "expected ValueError"\n'
        "    except ValueError:\n        pass\n"
    )
    chain = _chain(SHARED + invented, {"store.py": STORE})

    assert chain["envelope"]["diagnostics"]["tests_dropped"] == [
        "test_double_rejects_text"
    ]
    assert chain["gate"]["accept"] is False
    assert chain["gate"]["reason"].startswith(REASON)


def _whole(
    tests: str, workspace: dict[str, str], env: dict[str, str] | None = None
) -> dict[str, Any]:
    """The whole_file node alone, on an executor echo that passed."""
    import os

    payload = {
        "dependencies": {
            "executor": _dep({"tests_pass": True, "tests": tests}),
            "prune": _dep({"workspace": workspace}),
        }
    }
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "whole_file_run.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(env or {})},
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_pytest_that_cannot_run_fails_closed() -> None:
    result = _whole(
        INDEPENDENT,
        {"store.py": STORE},
        {"LLM_ORC_WHOLE_FILE_PYTEST_MODULE": "no_such_pytest_module"},
    )

    assert result["whole_file_ran"] is True
    assert result["whole_file_pass"] is False
    assert "could not finish" in result["whole_file_report"]


def test_a_run_that_overruns_its_budget_fails_closed() -> None:
    slow = "import time\ndef test_slow():\n    time.sleep(30)\n"
    result = _whole(slow, {}, {"LLM_ORC_ACCEPT_EXECUTOR_BUDGET": "1"})

    assert result["whole_file_pass"] is False
    assert "timed out" in result["whole_file_report"]


def test_a_file_with_no_collectable_tests_fails_closed() -> None:
    result = _whole("def helper():\n    return 1\n", {})

    assert result["whole_file_pass"] is False
    assert "no tests" in result["whole_file_report"]


def test_nothing_runs_when_the_executor_did_not_pass() -> None:
    payload = {"dependencies": {"executor": _dep({"tests_pass": False, "tests": "x"})}}
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "whole_file_run.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert json.loads(out) == {"whole_file_ran": False}


# --- the gate ----------------------------------------------------------------


def _gate(deps: dict[str, Any]) -> str:
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "accept_gate.py")],
        input=json.dumps({"dependencies": deps}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.strip()


def test_a_route_without_the_node_gets_the_same_gate_output_as_before() -> None:
    ok = {"tests_pass": True, "n_tests": 1}
    adequate = {"tests_adequate": True}
    deps = {"executor": _dep(ok), "judge": _dep(adequate)}

    assert json.loads(_gate(deps)) == {
        "accept": True,
        "tests_pass": True,
        "tests_adequate": True,
        "reason": "tests pass and are adequate",
    }
    failing = {"executor": _dep({"tests_pass": False}), "judge": _dep(adequate)}
    assert json.loads(_gate(failing))["reason"] == "tests did not pass"


def _gate_with(executor: dict[str, Any], whole: dict[str, Any]) -> dict[str, Any]:
    deps = {
        "executor": _dep(executor),
        "judge": _dep({"tests_adequate": True}),
        "whole_file": _dep(whole),
    }
    verdict: dict[str, Any] = json.loads(_gate(deps))
    return verdict


def test_a_node_that_skipped_an_all_async_suite_leaves_the_verdict_alone() -> None:
    whole = {"whole_file_ran": False, "whole_file_skipped": "async"}

    assert _gate_with({"tests_pass": True}, whole)["accept"] is True


def test_a_wired_node_that_did_not_run_without_a_reason_refuses() -> None:
    verdict = _gate_with({"tests_pass": True}, {"whole_file_ran": False})

    assert verdict["accept"] is False
    assert verdict["reason"].startswith(f"{NOT_RUN}: ")


def test_a_node_that_did_not_run_after_a_failed_executor_adds_no_reason() -> None:
    verdict = _gate_with({"tests_pass": False}, {"whole_file_ran": False})

    assert verdict["accept"] is False
    assert verdict["reason"] == "tests did not pass"


def test_a_wired_node_with_unreadable_output_refuses() -> None:
    deps = {
        "executor": _dep({"tests_pass": True}),
        "judge": _dep({"tests_adequate": True}),
        "whole_file": _dep("not json"),
    }
    verdict = json.loads(_gate(deps))

    assert verdict["accept"] is False
    assert NOT_RUN in verdict["reason"]


# --- isolation of the sandbox -------------------------------------------------


def _module(monkeypatch: Any) -> Any:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("whole_file_run")


def test_an_ini_file_above_the_sandbox_cannot_change_the_verdict(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """pytest looks for an ini file upward from the sandbox. One in a parent
    directory deselects every test; the empty one at the sandbox root stops
    the search."""
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -k no_such_test\n")
    module = _module(monkeypatch)

    passed, report = module.run_whole_file(
        INDEPENDENT, {"store.py": STORE}, base_dir=str(tmp_path)
    )

    assert passed is True, report


def test_a_workspace_conftest_is_honoured(tmp_path: Path, monkeypatch: Any) -> None:
    conftest = "import pytest\n@pytest.fixture\ndef answer():\n    return 42\n"
    suite = "def test_answer(answer):\n    assert answer == 42\n"
    module = _module(monkeypatch)

    passed, report = module.run_whole_file(
        suite, {"conftest.py": conftest}, base_dir=str(tmp_path)
    )

    assert passed is True, report


def test_the_child_environment_is_the_executors_plus_plugin_autoload_off(
    monkeypatch: Any,
) -> None:
    """Which plugins a host has installed must not decide the verdict: a
    marked async test passes where pytest-asyncio is installed and fails
    where it is not."""
    module = _module(monkeypatch)

    assert module._ENV == {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}


_WORKSPACE_CONFIGS = {
    "pytest.ini": "[pytest]\naddopts = --cov=todo\n",
    "tox.ini": "[pytest]\naddopts = --cov=todo\n",
    "setup.cfg": "[tool:pytest]\naddopts = --cov=todo\n",
    "pyproject.toml": '[tool.pytest.ini_options]\naddopts = "--cov=todo"\n',
}


@pytest.mark.parametrize("name", sorted(_WORKSPACE_CONFIGS))
def test_the_workspaces_own_pytest_options_never_decide_the_verdict(
    name: str, tmp_path: Path, monkeypatch: Any
) -> None:
    """``--cov`` with plugin autoload off is a usage error, which would refuse
    every test file written for that repo for a reason that has nothing to do
    with the tests. The run uses the sandbox's own configuration; the client's
    run, with the repo's options, remains the judge."""
    module = _module(monkeypatch)

    passed, report = module.run_whole_file(
        INDEPENDENT,
        {"store.py": STORE, name: _WORKSPACE_CONFIGS[name]},
        base_dir=str(tmp_path),
    )

    assert passed is True, report


@pytest.mark.parametrize("name", ["pytest.ini", "pyproject.toml"])
def test_a_suite_is_accepted_in_a_workspace_that_carries_pytest_options(
    name: str,
) -> None:
    """The same, through the real chain of scripts."""
    chain = _chain(INDEPENDENT, {"store.py": STORE, name: _WORKSPACE_CONFIGS[name]})

    assert chain["whole"]["whole_file_pass"] is True, chain["whole"]
    assert chain["envelope"]["diagnostics"]["accept"] is True, chain["gate"]


def test_a_workspace_config_file_is_still_materialized_as_shown(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The workspace ini is not overwritten: a test can read what the
    conversation showed."""
    module = _module(monkeypatch)
    reader = (
        "from pathlib import Path\n"
        "def test_ini_is_as_shown():\n"
        '    assert "addopts" in Path("pytest.ini").read_text()\n'
    )

    passed, report = module.run_whole_file(
        reader, {"pytest.ini": _WORKSPACE_CONFIGS["pytest.ini"]}
    )

    assert passed is True, report


def test_a_tmp_path_suite_leaves_nothing_in_the_hosts_temp_directory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Without ``--basetemp`` pytest keeps ``tmp_path`` directories under the
    host's temp directory (``pytest-of-<user>``), which outlives the run."""
    module = _module(monkeypatch)
    host_temp = tmp_path / "host_temp"
    host_temp.mkdir()
    sandboxes = tmp_path / "sandboxes"
    sandboxes.mkdir()
    monkeypatch.setattr(module, "_ENV", {**module._ENV, "TMPDIR": str(host_temp)})
    suite = (
        "def test_writes_a_file(tmp_path):\n"
        '    (tmp_path / "out.txt").write_text("x")\n'
        '    assert (tmp_path / "out.txt").read_text() == "x"\n'
    )

    passed, report = module.run_whole_file(suite, {}, base_dir=str(sandboxes))

    assert passed is True, report
    assert list(host_temp.iterdir()) == []


# --- a run that gave no verdict is not a verdict on the tests -----------------


def test_tests_that_share_state_are_reported_as_failed() -> None:
    chain = _chain(CAPTURED, {"todo.py": TODO})

    assert chain["whole"]["whole_file_kind"] == "failed"


def test_a_workspace_conftest_that_cannot_import_is_not_blamed_on_the_tests() -> None:
    """pytest exits 4 before running anything: the refusal stays (fail
    closed) but it must not tell the writer its tests interfere."""
    chain = _chain(
        INDEPENDENT,
        {"store.py": STORE, "conftest.py": "import no_such_module_xyz\n"},
    )
    gate = chain["gate"]
    retry = chain["envelope"]["diagnostics"]["retry_input"]

    assert chain["executor"]["tests_pass"] is True
    assert chain["whole"]["whole_file_kind"] == "not_run"
    assert gate["accept"] is False
    assert gate["reason"].startswith(f"{NOT_RUN}: ")
    assert REASON not in gate["reason"]
    assert NOT_RUN in retry
    assert "interfere" not in retry


def test_the_gate_words_a_run_without_a_verdict_apart_from_a_failed_run() -> None:
    def verdict(kind: str) -> dict[str, Any]:
        whole = {
            "whole_file_ran": True,
            "whole_file_pass": False,
            "whole_file_kind": kind,
            "whole_file_report": "boom",
        }
        deps = {
            "executor": _dep({"tests_pass": True}),
            "judge": _dep({"tests_adequate": True}),
            "whole_file": _dep(whole),
        }
        verdict_json: dict[str, Any] = json.loads(_gate(deps))
        return verdict_json

    assert verdict("not_run")["reason"] == f"{NOT_RUN}: boom"
    assert verdict("failed")["reason"] == f"{REASON}: boom"


def test_a_clean_exit_with_nothing_run_is_not_a_pass() -> None:
    """A workspace conftest can end pytest with exit 0 before any test runs."""
    result = _whole(
        INDEPENDENT, {"store.py": STORE, "conftest.py": "raise SystemExit(0)\n"}
    )

    assert result["whole_file_pass"] is False
    assert result["whole_file_kind"] == "not_run"


# --- a file with any async test is not run whole -----------------------------
# ``--deselect`` matches by node id PREFIX, so deselecting ``test_a`` also
# drops ``test_ab``: the sub-feature was removed and the bound is recorded.

ADDER = "todos = []\n\ndef add_todo(item):\n    todos.append(item)\n    return todos\n"
ASYNC_C = "async def test_c():\n    await asyncio.sleep(0)\n    assert True\n"
SHARED_SYNC = (
    "import asyncio\n"
    "from todo import add_todo\n"
    "def test_a():\n    assert add_todo('x') == ['x']\n"
    "def test_b():\n    assert add_todo('x') == ['x']\n"
)


def test_shared_state_beside_an_async_test_is_the_recorded_limit() -> None:
    """KNOWN LIMIT, no captured case: a file holding any ``async def test_*``
    is not run whole, so sync tests that share state beside it are accepted."""
    chain = _chain(SHARED_SYNC + ASYNC_C, {"todo.py": ADDER})

    assert chain["executor"]["tests_pass"] is True
    assert chain["whole"] == {"whole_file_ran": False, "whole_file_skipped": "async"}
    assert chain["envelope"]["diagnostics"]["accept"] is True


def test_an_async_test_whose_name_prefixes_a_sync_test_hides_nothing() -> None:
    """``--deselect test_a`` would also drop ``test_ab`` and report the rest as
    passed. The run is skipped instead, with no verdict, so the gate's verdict
    rests on the per-test run alone."""
    suite = (
        "import asyncio\n"
        "from todo import add_todo\n"
        "async def test_a():\n    await asyncio.sleep(0)\n"
        "def test_ab():\n    assert add_todo('x') == ['x']\n"
        "def test_ok():\n    assert add_todo('x') == ['x']\n"
    )
    chain = _chain(suite, {"todo.py": ADDER})

    assert chain["whole"] == {"whole_file_ran": False, "whole_file_skipped": "async"}
    assert chain["executor"]["tests_pass"] is True
    assert chain["envelope"]["diagnostics"]["accept"] is True


# --- the parent environment does not reach the run ---------------------------


def test_pytest_options_in_the_parent_environment_do_not_decide_the_verdict() -> None:
    result = _whole(
        INDEPENDENT,
        {"store.py": STORE},
        {"PYTEST_ADDOPTS": "-k no_such_test"},
    )

    assert result["whole_file_pass"] is True, result


def test_the_parents_python_path_does_not_reach_the_run(tmp_path: Path) -> None:
    (tmp_path / "host_only_module.py").write_text("VALUE = 1\n")
    suite = (
        "def test_the_host_module_is_not_importable():\n"
        "    try:\n"
        "        import host_only_module\n"
        "    except ImportError:\n"
        "        return\n"
        '    assert False, "the parent PYTHONPATH reached the run"\n'
    )

    result = _whole(suite, {}, {"PYTHONPATH": str(tmp_path)})

    assert result["whole_file_pass"] is True, result


# --- the summary line --------------------------------------------------------

SUBTESTS = (
    "import unittest\n"
    "class TestLoop(unittest.TestCase):\n"
    "    def test_each(self):\n"
    "        for i in range(3):\n"
    "            with self.subTest(i=i):\n"
    "                self.assertEqual(i, {expected})\n"
)


def test_a_green_suite_with_subtests_passes_whole() -> None:
    """pytest 9 prints ``1 passed, 3 subtests passed``: a multi-word segment."""
    result = _whole(SUBTESTS.format(expected="i"), {})

    assert result["whole_file_pass"] is True, result
    assert "1 passed" in result["whole_file_report"]


def test_a_failing_subtest_is_a_failed_run_with_a_count() -> None:
    result = _whole(SUBTESTS.format(expected="0"), {})

    assert result["whole_file_pass"] is False
    assert result["whole_file_kind"] == "failed"
    assert "2 failed" in result["whole_file_report"]
    assert "/" not in result["whole_file_report"]


def test_a_suite_where_every_test_is_skipped_is_not_a_deliverable() -> None:
    suite = "import pytest\n@pytest.mark.skip\ndef test_x():\n    pass\n"
    result = _whole(suite, {})

    assert result["whole_file_pass"] is False
    assert result["whole_file_kind"] == "not_run"
    assert result["whole_file_report"] == "no test passed (1 skipped)"
