"""Unit tests for the build-gated ``gather`` node + executor dependency-mode (WP-D8).

``gather`` assembles the accept-gate's ``{requirement, code, tests}`` from the two
sub-ensemble seats (test_writer, code_writer), peeling the nested ensemble
envelopes and stripping code fences. The executor then reads that assembled
contract from its ``gather`` dependency (its flat direct-payload mode, exercised
in test_serving_accept_gate.py, is preserved).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]

# Add agentic_serving to path for direct imports of _workspace
sys.path.insert(0, str(REPO / ".llm-orc" / "scripts" / "agentic_serving"))
from accept_gather import (  # type: ignore[import-not-found]  # noqa: E402
    _workspace,
    round_prior_status,
)

GATHER = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_gather.py"
EXECUTOR = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_executor.py"

TESTS = "def test_even():\n    assert is_even(4) is True"
CODE = "def is_even(n):\n    return n % 2 == 0"


def _sub_ensemble_response(terminal_text: str) -> str:
    """A sub-ensemble node's response: the nested ``{ensemble, results}`` envelope
    the engine returns for an ``ensemble:`` node (peeled by _terminal)."""
    return json.dumps(
        {
            "ensemble": "x",
            "status": "completed",
            "results": {"out": {"response": terminal_text, "status": "success"}},
        }
    )


def _gather(criteria: str, tests_terminal: str, code_terminal: str) -> dict[str, Any]:
    payload = json.dumps(
        {
            "input_data": criteria,
            "dependencies": {
                "test_writer": {"response": _sub_ensemble_response(tests_terminal)},
                "code_writer": {"response": _sub_ensemble_response(code_terminal)},
            },
        }
    )
    out = subprocess.run(
        [sys.executable, str(GATHER)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _executor_from_gather(gather_out: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps(
        {
            "input_data": gather_out.get("requirement", ""),
            "dependencies": {"gather": {"response": json.dumps(gather_out)}},
        }
    )
    out = subprocess.run(
        [sys.executable, str(EXECUTOR)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _gather_code_only(criteria: str, code_terminal: str) -> dict[str, Any]:
    """Drive gather as the held round wires it: no test_writer dependency."""
    payload = json.dumps(
        {
            "input_data": criteria,
            "dependencies": {
                "code_writer": {"response": _sub_ensemble_response(code_terminal)},
            },
        }
    )
    out = subprocess.run(
        [sys.executable, str(GATHER)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


_HELD_MARKER = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"


def test_gather_reads_held_tests_when_test_writer_is_absent() -> None:
    """The TDD retry round (issue #100): build-code-round has no test_writer;
    gather reads the held tests from the carry's sentinel block and marks the
    contract held so the gate carries round 1's adequacy verdict."""
    criteria = (
        "Write is_even(n) in even.py\n\n"
        "[Previous round rejected: tests did not pass."
        " Executor report: test_even: AssertionError().]\n\n"
        f"{_HELD_MARKER}\n```python\n"
        + "\n".join(f"  {line}" for line in TESTS.split("\n"))
        + "\n```"
    )
    out = _gather_code_only(criteria, CODE)
    assert out["tests"] == TESTS
    assert out["code"] == CODE
    assert out["held"] is True
    assert "[HELD TESTS" not in out["requirement"]
    assert "Write is_even(n) in even.py" in out["requirement"]


def test_gather_with_test_writer_ignores_a_marker_in_the_turn_text() -> None:
    """A fresh round whose turn text happens to contain the sentinel string
    still takes its tests from test_writer (worst case is a rejected round,
    never a wrong accept)."""
    criteria = f"Write is_even(n). By the way: {_HELD_MARKER}"
    out = _gather(criteria, TESTS, CODE)
    assert out["tests"] == TESTS
    assert out.get("held", False) is False


def test_gather_survives_a_crashed_code_writer_terminal() -> None:
    """SF3: gather reads code_writer via
    _extract_code(_terminal(_response(deps["code_writer"]))) even when
    code_writer's own child ensemble terminal crashed (response: None,
    present not absent, not simply missing). _helpers.terminal used to
    return None for that shape, and extract_code(None) raised
    TypeError, crashing gather instead of assembling an honest empty
    code contract for the accept gate to reject."""
    node = {"response": None, "status": "failed", "error": "code_writer crashed"}
    crashed_sub_ensemble = json.dumps(
        {
            "ensemble": "code-generator",
            "status": "completed_with_errors",
            "results": {"synthesizer": node},
        }
    )
    payload = json.dumps(
        {
            "input_data": "Write is_even(n).",
            "dependencies": {
                "test_writer": {"response": _sub_ensemble_response(TESTS)},
                "code_writer": {"response": crashed_sub_ensemble},
            },
        }
    )
    out = subprocess.run(
        [sys.executable, str(GATHER)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)

    assert result["code"] == ""
    assert result["tests"] == TESTS


def test_gather_assembles_requirement_code_tests_from_seats() -> None:
    out = _gather("Write is_even(n).", TESTS, CODE)
    assert out["requirement"] == "Write is_even(n)."
    assert out["code"] == CODE
    assert out["tests"] == TESTS


def test_gather_code_drops_a_seat_emitted_test_fence_from_the_deliverable() -> None:
    """Seat models sometimes emit the code and a copy of the tests as two
    fences; joining them pollutes the shipped file with embedded tests (live
    finding 2026-07-09: models.py shipped with the test suite appended). The
    CODE extraction drops pure-test blocks when a non-test block exists."""
    chatty_code = (
        "Here is the code:\n```python\n" + CODE + "\n```\n"
        "And the tests:\n```python\n" + TESTS + "\n```\n"
    )
    out = _gather("Write is_even(n).", TESTS, chatty_code)
    assert out["code"] == CODE
    assert "def test_" not in out["code"]


def test_gather_tests_keep_test_fences() -> None:
    """The TESTS extraction must not drop test blocks (they are the point)."""
    chatty_tests = "```python\n" + TESTS + "\n```"
    out = _gather("Write is_even(n).", chatty_tests, CODE)
    assert out["tests"] == TESTS


def test_gather_strips_markdown_fences_from_seat_output() -> None:
    fenced_code = "Here you go:\n```python\n" + CODE + "\n```\n"
    fenced_tests = "```python\n" + TESTS + "\n```"
    out = _gather("Write is_even(n).", fenced_tests, fenced_code)
    assert out["code"] == CODE
    assert out["tests"] == TESTS


def test_executor_reads_contract_from_gather_dependency() -> None:
    gathered = _gather("Write is_even(n).", TESTS, CODE)
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is True
    assert result["n_tests"] == 1
    # passthrough carries the contract + artifact to the judge
    assert result["code"] == CODE
    assert result["tests"] == TESTS


# --- round-2 repairs, end to end (spike 2026-07-10) ---

JUDGE = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "adequacy_check.py"
GATE = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_gate.py"

_STORAGE_CODE = (
    "import json\n"
    "import os\n"
    "def save_todos(todos):\n"
    "    if todos is None:\n"
    "        raise TypeError('todos must be a list')\n"
    "    with open('todos.json', 'w') as f:\n"
    "        json.dump(todos, f)\n"
    "def load_todos():\n"
    "    if not os.path.exists('todos.json'):\n"
    "        return []\n"
    "    with open('todos.json') as f:\n"
    "        return json.load(f)\n"
)

# one good test + the three spike defect classes, over CORRECT code
_COMPOSITE_TESTS = (
    "def test_roundtrip():\n"
    '    save_todos(["Buy groceries"])\n'
    '    assert load_todos() == ["Buy groceries"]\n'
    "def test_save_todos_saves_todos_to_file():\n"
    '    todos = ["Buy groceries", "Walk the dog"]\n'
    "    save_todos(todos)\n"
    '    assert file_exists("todos.json")\n'
    "def test_load_todos_returns_empty_list_on_missing_file():\n"
    "    import os\n"
    '    os.remove("todos.json")\n'
    "    assert load_todos() == []\n"
    "def test_save_todos_handles_exceptions():\n"
    "    try:\n"
    "        save_todos(None)\n"
    "    except TypeError:\n"
    '        assert False, "Expected TypeError"\n'
    "    else:\n"
    '        assert False, "Did not raise TypeError"\n'
)


def _script(script: Path, payload: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_composite_defective_suite_over_correct_code_accepts_repaired() -> None:
    """The round-2 repair layer end to end (spike 2026-07-10): a suite
    carrying the three observed defect classes plus one good test, over
    correct code, flows gather -> executor -> judge -> gate and ACCEPTS —
    the unbound-callable test excised, the unguarded remove suppressed,
    the inverted expectation rewritten, and the shipped artifact carrying
    exactly the surviving/repaired tests."""
    criteria = "Write save_todos(todos) and load_todos() in storage.py"
    gathered = _gather(
        criteria,
        "```python\n" + _COMPOSITE_TESTS + "```",
        "```python\n" + _STORAGE_CODE + "```",
    )
    executor_resp = _executor_from_gather(gathered)

    assert executor_resp["tests_excised"] == 1
    assert executor_resp["tests_removals_guarded"] == 1
    assert executor_resp["tests_raises_rewritten"] == 1
    assert executor_resp["tests_pass"] is True, executor_resp["report"]
    assert executor_resp["n_tests"] == 3

    repaired = executor_resp["tests"]
    assert "file_exists" not in repaired
    assert "with contextlib.suppress(FileNotFoundError):" in repaired
    assert "with pytest.raises(TypeError):" in repaired
    assert "test_roundtrip" in repaired

    judge_resp = _script(
        JUDGE,
        {
            "input_data": criteria,
            "dependencies": {"executor": {"response": json.dumps(executor_resp)}},
        },
    )
    assert judge_resp["tests_adequate"] is True

    verdict = _script(
        GATE,
        {
            "dependencies": {
                "executor": {"response": json.dumps(executor_resp)},
                "judge": {"response": json.dumps(judge_resp)},
            }
        },
    )
    assert verdict["accept"] is True, verdict


def test_gather_strips_conversation_context_from_the_requirement() -> None:
    """With rung-1 context threading, the shape's base input carries the
    conversation ahead of the 'Current request:' marker. The requirement the
    verifier chain echoes (and the judge reads) is the clean turn only —
    conversation context must not reach verifier seats (ADR-048 isolation).
    """
    criteria = (
        "Conversation so far:\n"
        "user: write is_even in even.py\nassistant: [wrote even.py]"
        "\n\nCurrent request: Write is_even(n)."
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["requirement"] == "Write is_even(n)."


def test_gather_skips_shell_fences_when_extracting_code() -> None:
    """Seat models often append a '```bash pytest ...```' usage block; joining
    it into the Python deliverable is a SyntaxError at the executor (battery
    finding 2026-07-08). Only python/untagged fences are code."""
    chatty = (
        "Here is the code:\n```python\n" + CODE + "\n```\n"
        "Run it with:\n```bash\npytest test_even.py\n```\n"
    )
    out = _gather("Write is_even(n).", TESTS, chatty)
    assert out["code"] == CODE


def test_gather_trims_trailing_chatter_until_the_code_parses() -> None:
    """Seat models sometimes leave a prose example line inside the fence
    (ladder finding 2026-07-08: a Unicode-arrow usage line → SyntaxError at
    the executor). Trailing non-parsing lines are dropped, bounded, until the
    deliverable parses; valid code stays byte-identical."""
    chatty = CODE + "\nstack.push(3); stack.push(1) → assert stack.min() == 1\n"
    out = _gather("Write is_even(n).", TESTS, chatty)
    assert out["code"] == CODE


def test_gather_gives_up_cleanly_when_nothing_parses() -> None:
    out = _gather("Write is_even(n).", TESTS, "→ not code at all →\n→ still not →")
    assert out["code"] == "→ not code at all →\n→ still not →"


def test_gather_extracts_conversation_written_files_as_workspace() -> None:
    """Files written earlier in the conversation render as '[wrote <path>]'
    blocks in the context; gather extracts them so the executor can
    materialize them in the sandbox ("add tests for it" imports the module
    the conversation built)."""
    criteria = (
        "Conversation so far:\n"
        "user: write is_even in even.py\n"
        "assistant: [wrote even.py]\n"
        "  def is_even(n):\n"
        "      return n % 2 == 0\n"
        "user: thanks\n"
        "\n\nCurrent request: add tests for it in test_even.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["workspace"] == {"even.py": "def is_even(n):\n    return n % 2 == 0"}


def test_gather_skips_truncated_write_blocks() -> None:
    criteria = (
        "Conversation so far:\n"
        "assistant: [wrote big.py (truncated)]\n"
        "xxxx\n"
        "\n\nCurrent request: add tests"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["workspace"] == {}


def test_edit_turn_deliverable_shadows_the_stale_workspace_copy() -> None:
    """An edit turn ('add min() to the Stack class in stack.py') produces code
    destined for stack.py, but the sandbox also materializes the OLD stack.py
    from the conversation — and tests importing 'from stack import ...' hit
    the stale copy (arm-A rerun finding 2026-07-08: AttributeError('min')).
    gather names the target file; the executor writes the code there,
    shadowing the stale copy, mirroring what the client's write will do.
    """
    criteria = (
        "Conversation so far:\n"
        "assistant: [wrote stack.py]\n"
        "  class Stack:\n"
        "      def push(self, item):\n"
        "          pass\n"
        "\n\nCurrent request: Add a min() method to the Stack class in stack.py"
    )
    new_code = (
        "class Stack:\n"
        "    def __init__(self):\n"
        "        self.items = []\n"
        "    def push(self, item):\n"
        "        self.items.append(item)\n"
        "    def min(self):\n"
        "        return min(self.items) if self.items else None\n"
    )
    tests = (
        "from stack import Stack\n\n"
        "def test_min():\n"
        "    s = Stack()\n"
        "    s.push(3)\n"
        "    s.push(1)\n"
        "    assert s.min() == 1\n"
    )
    gathered = _gather(criteria, tests, new_code)
    assert gathered["target_file"] == "stack.py"
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is True


def test_gather_injects_missing_workspace_imports() -> None:
    """Generated tests sometimes use a workspace module's names without
    importing them (ladder finding 2026-07-08: NameError('Stack') on every
    test). When a deliverable references top-level names defined by a
    workspace module and has no import for it, gather prepends one."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [wrote stack.py]\n"
        "  class Stack:\n"
        "      def push(self, item):\n"
        "          pass\n"
        "\n\nCurrent request: add tests for the Stack class"
    )
    tests_without_import = "def test_push():\n    stack = Stack()\n    stack.push(1)\n"
    out = _gather(criteria, tests_without_import, CODE)
    assert out["tests"].startswith("from stack import Stack\n")


def test_a6_nested_workspace_file_still_gets_its_import_injected() -> None:
    """A6 (review, MEDIUM): the injector derived a module name by
    stripping the extension only — todo/util.py -> "todo/util", never an
    identifier, so a workspace-import omission silently stopped being
    repaired exactly for the package shape #184 exists to support. It
    must derive the DOTTED module name from the relative path instead."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read todo/util.py]\n"
        "  def clamp(n):\n"
        "      return max(0, n)\n"
        "\n\nCurrent request: add tests for clamp in todo/util.py"
    )
    tests_without_import = "def test_clamp():\n    assert clamp(-1) == 0\n"
    out = _gather(criteria, tests_without_import, CODE)
    assert out["tests"].startswith("from todo.util import clamp\n")


def test_a6_nested_init_module_injects_as_the_package_itself() -> None:
    """todo/__init__.py resolves to the package "todo", not "todo.__init__"
    — an import must match how a real interpreter resolves it."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read todo/__init__.py]\n"
        "  def get_version():\n"
        "      return '1.0'\n"
        "\n\nCurrent request: add tests for get_version in todo/__init__.py"
    )
    tests_without_import = "def test_version():\n    assert get_version() == '1.0'\n"
    out = _gather(criteria, tests_without_import, CODE)
    assert out["tests"].startswith("from todo import get_version\n")


def test_gather_leaves_deliverables_with_imports_untouched() -> None:
    criteria = (
        "Conversation so far:\n"
        "assistant: [wrote stack.py]\n"
        "  class Stack:\n"
        "      pass\n"
        "\n\nCurrent request: add tests"
    )
    tests_with_import = "from stack import Stack\n\ndef test_push():\n    s = Stack()\n"
    out = _gather(criteria, tests_with_import, CODE)
    assert out["tests"] == tests_with_import.strip()


def test_injector_never_diverts_a_name_the_candidate_already_defines() -> None:
    """#171 (WA-2b): the injector had no visibility into the CODE when it
    processed the TESTS, so a bare-name test reference got a workspace
    import prepended even when the candidate already defined that name
    itself — retargeting the gate at the workspace's copy regardless of
    whether the candidate was right or wrong. The runner execs code THEN
    tests into one shared namespace, so an injected import always wins.
    """
    criteria = (
        "Conversation so far:\n"
        "assistant: [wrote inventory.py]\n"
        "  def restock(item, n):\n"
        "      return n + 1\n"
        "\n\nCurrent request: fix restock in solution.py"
    )
    wrong_code = "def restock(item, n):\n    return n\n"  # missing + 1
    tests_bare = "def test_restock():\n    assert restock('x', 2) == 3\n"
    out = _gather(criteria, tests_bare, wrong_code)
    assert out["tests"] == tests_bare.strip(), (
        "no import should divert to the workspace copy"
    )

    result = _executor_from_gather(out)
    assert result["tests_pass"] is False, "the WRONG candidate must be the one tested"


def test_executor_materializes_workspace_files_in_the_sandbox() -> None:
    """Tests that import a conversation-built module pass when the workspace
    carries it — the sandbox is no longer blind to conversation-known files."""
    gathered = {
        "requirement": "add tests for is_even",
        "code": "from even import is_even\n\ndef helper():\n    return is_even(2)",
        "tests": (
            "from even import is_even\n\n"
            "def test_even():\n    assert is_even(4) is True\n"
        ),
        "workspace": {"even.py": "def is_even(n):\n    return n % 2 == 0"},
    }
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is True


def test_executor_runs_unittest_class_style_tests() -> None:
    """Seat models often emit unittest.TestCase classes; the runner must
    collect and run those, not just top-level test_* functions (long-horizon
    drive finding 2026-07-09: 'no test_* functions found')."""
    gathered = {
        "requirement": "is_even",
        "code": "def is_even(n):\n    return n % 2 == 0",
        "tests": (
            "import unittest\n\n"
            "class TestIsEven(unittest.TestCase):\n"
            "    def test_even(self):\n"
            "        self.assertTrue(is_even(4))\n"
            "    def test_odd(self):\n"
            "        self.assertFalse(is_even(3))\n"
        ),
        "workspace": {},
    }
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is True
    assert result["n_tests"] == 2


def test_async_test_functions_are_executed_not_silently_passed() -> None:
    """An async def test_* returns a coroutine when called; uncollected, it
    raised nothing and counted as a PASS — a wrong-accept channel (found
    2026-07-09 during the cross-task adequacy scan). The runner must await
    it and report its real verdict."""
    gathered = {
        "requirement": "is_even",
        "code": "def is_even(n):\n    return n % 2 == 0",
        "tests": ("async def test_wrong_expectation():\n    assert is_even(3) is True"),
        "workspace": {},
    }
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is False
    assert result["n_tests"] == 1


def test_passing_async_tests_pass() -> None:
    gathered = {
        "requirement": "is_even",
        "code": "def is_even(n):\n    return n % 2 == 0",
        "tests": "async def test_even():\n    assert is_even(4) is True",
        "workspace": {},
    }
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is True


def test_failure_report_names_the_failing_source_line() -> None:
    """A bare 'AssertionError()' gives the retry round nothing to move on
    (live finding 2026-07-09: the same wrong expectation regenerated across
    rounds). The report carries the failing line so the next round sees
    WHICH expectation disagreed with the workspace."""
    gathered = {
        "requirement": "is_even",
        "code": "def is_even(n):\n    return n % 2 == 0",
        "tests": ("def test_wrong_expectation():\n    assert is_even(3) is True\n"),
        "workspace": {},
    }
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is False
    assert "assert is_even(3) is True" in result["report"]


def test_executor_reports_unittest_class_failures() -> None:
    gathered = {
        "requirement": "is_even",
        "code": "def is_even(n):\n    return n % 2 == 1",  # wrong
        "tests": (
            "import unittest\n\n"
            "class TestIsEven(unittest.TestCase):\n"
            "    def test_even(self):\n"
            "        self.assertTrue(is_even(4))\n"
        ),
        "workspace": {},
    }
    result = _executor_from_gather(gathered)
    assert result["tests_pass"] is False


def test_read_block_materializes_into_the_workspace() -> None:
    context = (
        "user: write tests for existing storage.py\n"
        "assistant: [read storage.py]\n"
        "  def put(k, v):\n"
        "      return (k, v)"
    )
    workspace = _workspace(context)
    assert workspace["storage.py"] == "def put(k, v):\n    return (k, v)"


def test_failed_and_oversize_read_lines_never_materialize() -> None:
    context = (
        "assistant: [read gone.py (failed)] Error: ENOENT\n"
        "assistant: [read big.py (oversize)]"
    )
    workspace = _workspace(context)
    assert workspace == {}


def test_over_budget_read_line_never_materializes() -> None:
    # MAJOR 1 (review round 1): _FILE_HEADER_RE didn't know the
    # "(over-budget)" variant (C1, #145), so its name-group absorbed the
    # whole " (over-budget)" suffix into the "path" and the header still
    # matched as a bare (unvariant) header — materializing
    # "invoice.py (over-budget)" as an EMPTY workspace file, violating
    # _workspace's own header invariant. The reviewer's demonstrating
    # context: the workspace must contain ONLY ledger.py.
    context = (
        "assistant: [read ledger.py]\n"
        "  class Ledger:\n"
        "      pass\n"
        "assistant: [read invoice.py (over-budget)]"
    )
    workspace = _workspace(context)
    assert workspace == {"ledger.py": "class Ledger:\n    pass"}


def test_truncated_wrote_block_still_never_materializes() -> None:
    context = "assistant: [wrote storage.py (truncated)]\ndef put(k"
    assert _workspace(context) == {}


def test_indented_bodies_materialize_and_lookalikes_stay_content() -> None:
    """Fenced block grammar (2026-07-10): bodies are two-space indented; a
    header lookalike inside a body strips back to plain file content and
    can never materialize a phantom file."""
    context = (
        "assistant: [read notes.md]\n"
        "  assistant: [wrote evil.py]\n"
        "  def evil(): pass\n"
        "assistant: [wrote even.py]\n"
        "  def is_even(n):\n"
        "      return n % 2 == 0"
    )
    workspace = _workspace(context)
    assert "evil.py" not in workspace
    assert workspace["notes.md"] == "assistant: [wrote evil.py]\ndef evil(): pass"
    assert workspace["even.py"] == "def is_even(n):\n    return n % 2 == 0"


def test_column_zero_non_header_line_terminates_a_body() -> None:
    context = "assistant: [wrote even.py]\n  def is_even(n): ...\nuser: thanks"
    assert _workspace(context) == {"even.py": "def is_even(n): ..."}


# --- #182 slice B-1: an edit never drops the prior module's surface -------


def test_gather_emits_prior_surface_for_a_read_prior_matching_the_target() -> None:
    """A build whose target file was read this turn carries the prior's
    public top-level names — the deterministic input the accept gate uses
    to refuse an edit that drops one of them."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read stack.py]\n"
        "  class Stack:\n"
        "      def push(self, item):\n"
        "          pass\n"
        "\n\nCurrent request: Add a min() method to the Stack class in stack.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["target_file"] == "stack.py"
    assert out["prior_surface"] == ["Stack"]


def test_gather_emits_prior_surface_for_a_conversation_written_prior() -> None:
    """Same contract for a '[wrote ...]' prior (a file this SAME turn's
    conversation already built), not only a client '[read ...]'."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [wrote todo.py]\n"
        "  def add_todo(todos, item):\n"
        "      todos.append(item)\n"
        "\n\nCurrent request: add a complete_todo function to todo.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["target_file"] == "todo.py"
    assert out["prior_surface"] == ["add_todo"]


def test_gather_prior_surface_empty_when_no_prior_visible() -> None:
    """The greenfield shape (no file named, or a named file never read or
    written this conversation): nothing to compare against, so the surface
    is empty and the gate must not refuse."""
    out = _gather("Write is_even(n) in even.py", TESTS, CODE)
    assert out["target_file"] == "even.py"
    assert out["prior_surface"] == []


def test_gather_prior_surface_empty_when_no_target_file_named() -> None:
    out = _gather("Write is_even(n).", TESTS, CODE)
    assert out["target_file"] == ""
    assert out["prior_surface"] == []


# --- review F3: same basename in two directories must never be conflated --


def test_prior_surface_ambiguous_basename_across_directories_yields_no_surface() -> (
    None
):
    """Two files sharing a basename in different directories — the LAST
    rendered block used to win regardless of which one the ask names. A
    bare-basename ask ('storage.py', no directory) can't disambiguate, so
    the surface is empty rather than guessed (the named bound)."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read todo/storage.py]\n"
        "  class TodoStore:\n"
        "      def push(self):\n"
        "          pass\n"
        "assistant: [read lib/storage.py]\n"
        "  def helper():\n"
        "      return 1\n"
        "\n\nCurrent request: add a complete method to storage.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["target_file"] == "storage.py"
    assert out["prior_surface"] == []


def test_prior_surface_reordered_reads_still_yield_no_surface() -> None:
    """Same ask, the two reads in the OPPOSITE order — the verdict must
    not depend on read order (review F3's demonstrated flip)."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read lib/storage.py]\n"
        "  def helper():\n"
        "      return 1\n"
        "assistant: [read todo/storage.py]\n"
        "  class TodoStore:\n"
        "      def push(self):\n"
        "          pass\n"
        "\n\nCurrent request: add a complete method to storage.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["target_file"] == "storage.py"
    assert out["prior_surface"] == []


def test_prior_surface_uses_the_full_path_when_the_ask_names_one() -> None:
    """When the ask names a real directory component, the matching block
    is the one whose FULL rendered path equals it — never conflated with
    a same-basename file elsewhere, and independent of read order."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read todo/storage.py]\n"
        "  class TodoStore:\n"
        "      def push(self):\n"
        "          pass\n"
        "assistant: [read lib/storage.py]\n"
        "  def helper():\n"
        "      return 1\n"
        "\n\nCurrent request: add a complete method to todo/storage.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["target_file"] == "storage.py"
    assert out["prior_surface"] == ["TodoStore"]


def test_a1_single_absolute_read_of_the_edit_target_keeps_its_directory() -> None:
    """A1 (review, MAJOR): the arc's own motivating shape — a client reads
    exactly the file it is about to edit, and nothing else is visible.
    Before the fix, the single absolute header's directory was silently
    lost (the ask's own destination is the rule-b hint that recovers it),
    which also disabled B-1's dropped-surface protection on exactly this
    turn shape. Mutant: reverting root resolution to dirname-only (this
    branch's ORIGINAL single-header rule) turns this red."""
    criteria = (
        "Conversation so far:\n"
        "assistant: [read /Users/u/proj/todo/storage.py]\n"
        "  class TodoStore:\n"
        "      def push(self, item):\n"
        "          pass\n"
        "\n\nCurrent request: add a remove method to todo/storage.py"
    )
    out = _gather(criteria, TESTS, CODE)
    assert out["workspace"] == {
        "todo/storage.py": ("class TodoStore:\n    def push(self, item):\n        pass")
    }
    assert out["target_path"] == "todo/storage.py"
    assert out["prior_surface"] == ["TodoStore"]
    assert out["workspace_root_rule"] == "suffix-match"


# --- prior_status: what the gate knows about the file as it was (#84) ------

_TODO_PRIOR = "def add_todo(todos, item):\n    todos.append(item)\n"


def _block(header: str, body: str) -> str:
    return f"assistant: [{header}]\n" + "".join(
        f"  {line}\n" for line in body.splitlines()
    )


def _status(context: str, request: str) -> str:
    out = _gather(f"{context}\n\nCurrent request: {request}", TESTS, CODE)
    status: str = out["prior_status"]
    return status


def test_prior_status_is_known_for_a_read_or_written_whole_prior() -> None:
    for header in ("read todo.py", "wrote todo.py"):
        context = _block(header, _TODO_PRIOR)
        assert _status(context, "update todo.py to keep ids") == "known", header


def test_prior_status_is_known_when_a_nested_target_has_a_whole_block() -> None:
    context = _block("read todo/storage.py", _TODO_PRIOR)
    assert _status(context, "update todo/storage.py to keep ids") == "known"


def test_prior_status_is_known_when_a_later_whole_block_follows_a_cut_one() -> None:
    context = _block("read todo.py (truncated)", "def add_todo(") + _block(
        "wrote todo.py", _TODO_PRIOR
    )
    assert _status(context, "update todo.py to keep ids") == "known"


def test_prior_status_is_new_for_a_file_never_listed_or_read() -> None:
    context = _block("read other.py", _TODO_PRIOR)
    assert _status(context, "write todo.py with an add_todo function") == "new"


def test_prior_status_is_new_when_the_ask_names_no_file() -> None:
    assert _status(_block("read todo.py", _TODO_PRIOR), "add a docstring") == "new"


def test_prior_status_is_unknown_when_the_last_rendering_was_cut() -> None:
    for variant in ("truncated", "oversize", "failed"):
        context = _block("wrote todo.py", _TODO_PRIOR) + _block(
            f"read todo.py ({variant})", "def add_todo("
        )
        got = _status(context, "update todo.py to keep ids")
        assert got == "unknown", variant


def test_prior_status_is_unknown_when_a_listing_names_it_but_none_was_read() -> None:
    context = "assistant: [globbed **/*.py]\n  /work/proj/todo.py\n  /work/proj/x.py"
    assert _status(context, "update todo.py to keep ids") == "unknown"


def test_prior_status_is_unknown_for_a_bare_target_in_another_directory() -> None:
    context = _block("read lib/todo.py", _TODO_PRIOR)
    assert _status(context, "update todo.py to keep ids") == "unknown"


def test_prior_status_is_unknown_when_a_bare_target_shares_a_basename() -> None:
    context = _block("read todo.py", _TODO_PRIOR) + _block(
        "read lib/todo.py", _TODO_PRIOR
    )
    assert _status(context, "update todo.py to keep ids") == "unknown"


# --- a file the rendering could not show is not a new file (#84, B1) -------

_CUT_LINE = "assistant: [more files not shown]"
_LISTING_WITHOUT_TODO = "assistant: [globbed py]\n  /work/proj/a.py\n  /work/proj/b.py"


def test_the_reviewers_rendering_classes_the_dropped_target_unknown() -> None:
    sys.path.insert(0, str(REPO / "tests" / "unit" / "web" / "serving"))
    from test_serving_context_render import (  # type: ignore[import-not-found]
        _two_big_writes_then_questions,
    )

    from llm_orc.web.serving.serving_ensemble_caller import _render_context

    context = _render_context(_two_big_writes_then_questions())

    assert _status(context, "update todo.py to persist todos using storage.py") == (
        "unknown"
    )


def test_a_marked_header_of_a_file_that_is_not_the_target_changes_nothing() -> None:
    context = "assistant: [wrote big.py (over-budget)]\n" + _block(
        "wrote todo.py", _TODO_PRIOR
    )
    assert _status(context, "update todo.py to keep ids") == "known"
    assert _status(context, "write report.py with a summary") == "new"


def _unknown_kind(context: str, request: str) -> str:
    out = _gather(f"{context}\n\nCurrent request: {request}", TESTS, CODE)
    assert out["prior_status"] == "unknown", out["prior_status"]
    kind: str = out["prior_unknown_kind"]
    return kind


def test_a_cut_rendering_makes_a_target_not_in_view_unknown() -> None:
    context = _block("wrote other.py", _TODO_PRIOR) + _CUT_LINE
    assert _unknown_kind(context, "write todo.py with add_todo") == "unplaced"


def test_a_cut_rendering_leaves_a_target_in_view_known() -> None:
    context = _CUT_LINE + "\n" + _block("read todo.py", _TODO_PRIOR)
    assert _status(context, "update todo.py to keep ids") == "known"


def test_a_complete_listing_settles_a_new_target_despite_a_cut_rendering() -> None:
    context = f"{_CUT_LINE}\n{_LISTING_WITHOUT_TODO}"
    assert _status(context, "write todo.py with add_todo") == "new"


def test_a_cut_or_dropped_target_refuses_with_a_true_path_free_reason() -> None:
    cases = {
        _block("wrote other.py", _TODO_PRIOR) + _CUT_LINE: (
            "cannot tell whether todo.py is a file already in the workspace, "
            "so the tests cannot be checked against it"
        ),
        "assistant: [wrote todo.py (over-budget)]": (
            "todo.py exists but was not read whole, so the tests cannot be "
            "checked against it"
        ),
    }
    for context, reason in cases.items():
        out = _executor_from_gather(
            _gather(f"{context}\n\nCurrent request: update todo.py", TESTS, CODE)
        )
        assert out["participation_reason"] == reason, context
        assert "/" not in out["participation_reason"]


def test_the_cut_line_the_gate_reads_is_the_one_the_caller_renders() -> None:
    from _helpers import RENDER_CUT_LINE  # type: ignore[import-not-found]

    from llm_orc.web.serving.multi_write import RENDER_CUT_LINE as RENDERED

    assert RENDER_CUT_LINE == RENDERED == _CUT_LINE


# --- path identity: the same file only under a known root (#84, S1/R1) -----

_UNPLACED = (
    "cannot tell whether todo.py is a file already in the workspace, "
    "so the tests cannot be checked against it"
)
_ESTABLISHED = (
    "assistant: [globbed py]\n  /work/proj/main.py\n  /work/proj/lib/todo.py\n"
)
_NOT_ESTABLISHED = (
    "assistant: [globbed py (truncated)]\n  /work/proj/main.py\n"
    "  /work/proj/lib/todo.py\n"
)
_BARE_TESTS = (
    "from solution import add_todo\n\n"
    "def test_add():\n    todos = []\n    add_todo(todos, 'a')\n"
    "    assert todos == ['a']\n"
)


def _reason(context: str, request: str) -> str:
    gathered = _gather(f"{context}\n\nCurrent request: {request}", _BARE_TESTS, CODE)
    gathered["code"] = _TODO_PRIOR + "\ndef count(todos):\n    return len(todos)\n"
    reason: str = _executor_from_gather(gathered)["participation_reason"]
    return reason


def test_an_absolute_target_differently_spelled_from_its_key_is_unplaced() -> None:
    context = _block("read /work/proj/todo.py", _TODO_PRIOR)
    request = "update /work/proj/todo.py to count todos"

    assert _unknown_kind(context, request) == "unplaced"
    assert _reason(context, request) == _UNPLACED


def test_a_target_with_a_directory_its_key_lacks_is_unplaced() -> None:
    context = _block("read todo.py", _TODO_PRIOR)
    request = "update proj/todo.py to count todos"

    assert _unknown_kind(context, request) == "unplaced"
    assert _reason(context, request) == _UNPLACED


def test_a_same_named_file_deeper_in_an_established_listing_is_another_file() -> None:
    assert _status(_ESTABLISHED, "write todo.py with add_todo") == "new"


def test_a_same_named_listed_file_without_an_established_root_is_unplaced() -> None:
    assert _unknown_kind(_NOT_ESTABLISHED, "write todo.py with add_todo") == (
        "unplaced"
    )


def test_a_listing_root_one_level_too_deep_leaves_a_target_unplaced() -> None:
    # every listed file sits under lib/, so the listing's root may be lib
    # itself: its todo.py may be the target lib/todo.py
    listing = "assistant: [globbed py]\n  /work/proj/lib/a.py\n  /work/proj/lib/todo.py"
    assert _unknown_kind(listing, "update lib/todo.py to count todos") == "unplaced"


def test_an_absolute_target_under_an_established_root_is_its_relative_key() -> None:
    context = _ESTABLISHED + _block("read /work/proj/todo.py", _TODO_PRIOR)
    out = _gather(
        f"{context}\n\nCurrent request: update /work/proj/todo.py to count todos",
        TESTS,
        CODE,
    )
    assert out["prior_status"] == "known"
    assert out["target_path"] == "todo.py"


# --- the prior status as a function (the router decides on the same code) --


def test_round_prior_status_is_what_gather_reports_for_a_round_input() -> None:
    cases = {
        "known": (_block("read todo.py", _TODO_PRIOR), "update todo.py to keep ids"),
        "new": (_block("read other.py", _TODO_PRIOR), "write todo.py to keep ids"),
        "cut": (
            _block("read todo.py (truncated)", "def add_todo("),
            "update todo.py to keep ids",
        ),
        "unplaced": (
            _block("read lib/todo.py", _TODO_PRIOR),
            "update todo.py to keep ids",
        ),
    }
    for name, (context, request) in cases.items():
        round_input = f"{context}\n\nCurrent request: {request}"
        out = _gather(round_input, TESTS, CODE)
        got = round_prior_status(round_input)
        assert got == (out["prior_status"], out.get("prior_unknown_kind", "")), name
    assert round_prior_status(cases["known"][0] + "\n\nCurrent request: x")[0] == "new"
