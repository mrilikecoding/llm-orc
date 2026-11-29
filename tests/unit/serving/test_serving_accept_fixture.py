"""The accept gate's runner provides pytest's ``tmp_path`` and names any other
fixture it cannot provide (#182).

Captured 2026-11-28: a test-writer matched the existing suite's style and
wrote ``def test_x(tmp_path)``; the runner called it with no arguments, every
round failed with Python's generic missing-argument TypeError, and correct
code was refused. Everything here drives the real executor and runner as
subprocesses.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
EXECUTOR = SCRIPTS / "accept_executor.py"
RUNNER = SCRIPTS / "accept_executor_runner.py"

STORE = """\
import json
from pathlib import Path


class TodoStore:
    def __init__(self, path):
        self.path = Path(path)

    def _load(self):
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text())

    def add(self, text):
        todos = self._load()
        todos.append({"id": len(todos) + 1, "text": text})
        self.path.write_text(json.dumps(todos))

    def list(self):
        return self._load()

    def remove(self, todo_id):
        todos = self._load()
        kept = [t for t in todos if t["id"] != todo_id]
        if len(kept) == len(todos):
            raise KeyError(todo_id)
        self.path.write_text(json.dumps(kept))
"""

# a remove() that does nothing, not even raise
WRONG_STORE = STORE.replace(
    "        todos = self._load()\n        kept =", "        return\n        kept ="
)

CAPTURED_TESTS = """\
def test_remove_deletes_todo(tmp_path):
    store = TodoStore(tmp_path / "t.json")
    store.add("a")
    store.add("b")
    store.remove(1)
    assert [t["text"] for t in store.list()] == ["b"]

def test_remove_raises_keyerror(tmp_path):
    store = TodoStore(tmp_path / "t.json")
    try:
        store.remove(1)
        assert False, "expected KeyError"
    except KeyError:
        pass
"""


def _executor(code: str, tests: str) -> dict[str, Any]:
    payload = json.dumps({"requirement": "r", "code": code, "tests": tests})
    out = subprocess.run(
        [sys.executable, str(EXECUTOR)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "10"},
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _runner(code: str, tests: str, sandbox: Path) -> dict[str, Any]:
    """The runner's legacy whole-run: every test in ONE process."""
    sandbox.mkdir()
    (sandbox / "solution.py").write_text(code)
    (sandbox / "tests.py").write_text(tests)
    argv = [
        sys.executable,
        str(RUNNER),
        str(sandbox / "solution.py"),
        str(sandbox / "tests.py"),
    ]
    out = subprocess.run(
        argv, capture_output=True, text=True, cwd=sandbox, check=True
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_1_the_captured_case_is_accepted() -> None:
    r = _executor(STORE, CAPTURED_TESTS)
    assert r["report"] == "all passed"
    assert r["tests_pass"] is True
    assert r["n_tests"] == 2


def test_2_each_test_gets_its_own_empty_directory(tmp_path: Path) -> None:
    def body(name: str) -> str:
        return (
            f"def test_{name}(tmp_path):\n"
            "    import pathlib\n"
            "    assert isinstance(tmp_path, pathlib.Path)\n"
            "    assert tmp_path.is_dir()\n"
            "    assert list(tmp_path.iterdir()) == []\n"
            "    (tmp_path / 'same.txt').write_text('x')\n"
        )

    for label, tests in (
        ("ab", body("a") + body("b")),
        ("ba", body("b") + body("a")),
    ):
        # one process, both tests: only a per-test directory passes
        v = _runner("", tests, tmp_path / label)
        assert v["report"] == "all passed", label
        assert v["n_tests"] == 2
    assert _executor("", body("a") + body("b"))["report"] == "all passed"


def test_3_the_directory_is_inside_the_sandbox_and_gone_after(
    tmp_path: Path,
) -> None:
    seen = tmp_path / "seen.txt"
    tests = (
        "import pathlib, sys\n"
        "def test_where(tmp_path):\n"
        "    root = pathlib.Path(sys.path[0]).resolve()\n"
        "    assert root in tmp_path.resolve().parents\n"
        f"    pathlib.Path({str(seen)!r}).write_text(str(tmp_path))\n"
        "    (tmp_path / 'f.txt').write_text('x')\n"
    )
    r = _executor("", tests)
    assert r["report"] == "all passed"
    recorded = Path(seen.read_text())
    assert not recorded.exists()
    assert not recorded.parent.exists()  # the sandbox itself is gone too


def test_4_a_wrong_implementation_still_fails() -> None:
    r = _executor(WRONG_STORE, CAPTURED_TESTS)
    assert r["tests_pass"] is False
    assert "test_remove_deletes_todo" in r["report"]
    assert "AssertionError" in r["report"]
    assert "does not provide" not in r["report"]


def test_5_an_unprovided_fixture_is_named_and_not_called() -> None:
    tests = (
        "def test_out(capsys):\n"
        "    raise RuntimeError('MARKER_RAN')\n"
        "def test_mixed(tmp_path, monkeypatch):\n"
        "    raise RuntimeError('MARKER_RAN')\n"
        "def test_x(n=3):\n"
        "    assert n == 3\n"
    )
    r = _executor("", tests)
    assert r["tests_pass"] is False
    assert "MARKER_RAN" not in r["report"]
    named = "test_out needs the fixture 'capsys', which this gate does not provide"
    assert named in r["report"]
    assert "test_mixed needs the fixture 'monkeypatch'" in r["report"]
    assert "'tmp_path'" not in r["report"]
    assert "test_x" not in r["report"]  # the defaulted test ran and passed
    assert "missing 1 required" not in r["report"]


def test_7_a_parameter_beats_a_module_level_tmp_path() -> None:
    tests = (
        "tmp_path = 1\n"
        "def test_param(tmp_path):\n"
        "    assert tmp_path != 1\n"
        "    assert tmp_path.is_dir()\n"
        "def test_global():\n"
        "    assert tmp_path == 1\n"
    )
    r = _executor("", tests)
    assert r["report"] == "all passed"
    assert r["n_tests"] == 2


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
        env={**os.environ, "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "10"},
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _dep(value: Any) -> dict[str, str]:
    return {"response": value if isinstance(value, str) else json.dumps(value)}


def _sub_ensemble(terminal_text: str) -> str:
    return json.dumps(
        {
            "ensemble": "x",
            "status": "completed",
            "results": {"out": {"response": terminal_text, "status": "success"}},
        }
    )


def _round_tail(code: str, tests: str) -> dict[str, Any]:
    """gather -> executor -> judge -> accept_gate -> envelope, all real."""
    writers = {
        "code_writer": _dep(_sub_ensemble(f"```python\n{code}```\n")),
        "test_writer": _dep(_sub_ensemble(f"```python\n{tests}```\n")),
    }
    request = "Current request: add remove(todo_id) to TodoStore, with tests"
    gather = _node("accept_gather.py", writers, input_data=request)
    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    gate = _node("accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)})
    envelope = _node(
        "build_gated_envelope.py",
        {
            "code_writer": writers["code_writer"],
            "executor": _dep(executor),
            "accept_gate": _dep(gate),
        },
    )
    return {"executor": executor, "gate": gate, "envelope": envelope}


def test_8_the_captured_case_passes_the_whole_round_tail() -> None:
    tail = _round_tail(STORE, CAPTURED_TESTS)
    assert tail["executor"]["tests_excised"] == 0
    assert tail["executor"]["n_tests"] == 2
    assert tail["gate"]["tests_adequate"] is True
    assert tail["gate"]["accept"] is True


def test_the_unprovided_report_reaches_the_retry_prompt_path_free() -> None:
    tests = "def test_out(capsys):\n    assert 1 + 1 == 2\n"
    diagnostics = _round_tail(STORE, tests)["envelope"]["diagnostics"]
    assert diagnostics["accept"] is False
    retry = diagnostics["retry_input"]
    named = "test_out needs the fixture 'capsys', which this gate does not provide"
    assert named in retry
    assert "/" not in retry.split("Executor report:", 1)[1].split("]", 1)[0]


def test_a_generator_test_is_a_failure_not_a_silent_pass() -> None:
    tests = (
        "def test_plain():\n    assert False\n    yield 1\n"
        "def test_fix(tmp_path):\n    assert False\n    yield 1\n"
        "async def test_agen():\n    assert False\n    yield 1\n"
    )
    r = _executor("", tests)
    assert r["tests_pass"] is False
    for name in ("test_plain", "test_fix", "test_agen"):
        assert f"{name} is a generator function; its body did not run" in r["report"]


def test_the_new_report_lines_are_bounded_and_single_line() -> None:
    long = "test_" + "x" * 5000
    tests = f"def {long}(capsys):\n    pass\ndef {long}_g():\n    yield 1\n"
    r = _executor("", tests)
    assert len(r["report"]) < 600
    assert "\n" not in r["report"]


# --- retry routing: an unprovided fixture is not fixable by new code ---

_CAPSYS_TEST = "def test_out(capsys):\n    assert TodoStore('x.json').list() == []\n"
_ROUTE = SCRIPTS / "route_round.py"
_HELD = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"


def _route(retry_input: str) -> str:
    out = subprocess.run(
        [sys.executable, str(_ROUTE)],
        input=json.dumps({"input": retry_input}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return str(json.loads(out)["target"])


def test_the_executor_carries_the_unprovided_fixture_names() -> None:
    tests = (
        "def test_a(capsys):\n    pass\n"
        "def test_b(monkeypatch, capsys):\n    pass\n"
        "def test_c(tmp_path):\n    pass\n"
    )
    assert _executor("", tests)["fixtures_unprovided"] == ["capsys", "monkeypatch"]


def test_the_executor_output_is_unchanged_when_no_fixture_is_unprovided() -> None:
    assert "fixtures_unprovided" not in _executor(STORE, CAPTURED_TESTS)


def test_a_round_failing_only_on_an_unprovided_fixture_is_not_held() -> None:
    tail = _round_tail(STORE, CAPTURED_TESTS + _CAPSYS_TEST)
    diagnostics = tail["envelope"]["diagnostics"]
    assert diagnostics["tests_adequate"] is True
    assert diagnostics["accept"] is False
    retry = diagnostics["retry_input"]
    assert _HELD not in retry
    assert "The tests need fixtures this gate does not provide (capsys)" in retry
    assert "use only tmp_path or no fixtures" in retry
    assert _route(retry) == "build-gated-round"


def test_a_round_with_an_ordinary_failure_and_an_unprovided_fixture_is_not_held() -> (
    None
):
    tail = _round_tail(WRONG_STORE, CAPTURED_TESTS + _CAPSYS_TEST)
    retry = tail["envelope"]["diagnostics"]["retry_input"]
    assert _HELD not in retry
    assert "(capsys)" in retry
    assert _route(retry) == "build-gated-round"


def _indented(text: str) -> str:
    """Held tests embedded two spaces in, every line, so no line of them is
    column 0 and they come back byte for byte."""
    return "\n".join(f"  {line}" for line in text.split("\n"))


def test_an_ordinary_failure_with_adequate_tests_is_held_as_before() -> None:
    tail = _round_tail(WRONG_STORE, CAPTURED_TESTS)
    executor = tail["executor"]
    diagnostics = tail["envelope"]["diagnostics"]
    assert diagnostics["tests_adequate"] is True
    expected = (
        "\n\n"
        f"[Previous round rejected: {diagnostics['accept_reason']}."
        f" Executor report: {executor['report']}."
        " The tests below are the spec; write code that passes them.]\n\n"
        f"{_HELD}\n```python\n{_indented(executor['tests'])}\n```"
    )
    assert diagnostics["retry_input"] == expected
    assert _route(diagnostics["retry_input"]) == "build-code-round"


def test_the_fixture_note_lists_at_most_five_names() -> None:
    names = [f"fx{i}" for i in range(9)]
    tests = "".join(f"def test_{n}({n}):\n    pass\n" for n in names)
    retry = _round_tail(STORE, tests)["envelope"]["diagnostics"]["retry_input"]
    note = retry.split("The tests need fixtures", 1)[1].split(";", 1)[0]
    assert "fx0, fx1, fx2, fx3, fx4" in note
    assert "fx5" not in note


def test_the_whole_run_path_carries_unprovided_fixtures_too() -> None:
    # a nested test def sends the executor down its single whole-run path
    tests = "if True:\n    def test_n(capsys):\n        pass\n"
    assert _executor("", tests)["fixtures_unprovided"] == ["capsys"]


def test_keyword_only_parameters_are_provided_or_named() -> None:
    tests = (
        "def test_kw(*, tmp_path):\n"
        "    assert tmp_path.is_dir()\n"
        "def test_kw_missing(*, capsys):\n"
        "    raise RuntimeError('MARKER_RAN')\n"
    )
    r = _executor("", tests)
    assert "MARKER_RAN" not in r["report"]
    assert r["report"] == (
        "test_kw_missing needs the fixture 'capsys', which this gate does not provide"
    )
    assert r["fixtures_unprovided"] == ["capsys"]


def test_an_async_test_with_tmp_path_is_provided_and_awaited() -> None:
    tests = (
        "async def test_a(tmp_path):\n"
        "    assert tmp_path.is_dir()\n"
        "async def test_b(tmp_path):\n"
        "    assert False, 'awaited'\n"
    )
    r = _executor("", tests)
    assert r["tests_pass"] is False
    assert "test_b: AssertionError" in r["report"]
    assert "test_a" not in r["report"]
