"""#171: the deliverable must participate in its own acceptance.

``accept = tests_pass AND tests_adequate`` (accept_gate.py). Neither input
can observe that the deliverable is wrong: the executor's ``_materialize``
shadows the target file only, so tests that exercise another workspace
module pass against any deliverable at all, and ``adequacy_check.py`` is a
static analysis of the tests alone and never sees the code. Measured through
the real chain, a suite satisfied entirely by the workspace accepted junk
content on two of three target-file shapes, and every import dialect
(``import X`` + attribute, aliased import, star import, a facade re-export,
and the injector's own diversion) defeated a static "tests reference the
candidate" rule.

The fix (design: docs/plans/2026-08-31-171-gate-participation-design.md) is
a RUNTIME ABLATION CONTROL in accept_executor.py: when the suite passes and
the deliverable is non-empty, run one more child with the SAME workspace and
repaired tests but the deliverable's bytes absent. If that control also
passes, the tests never exercised the deliverable, and accept must come out
False with a path-free, honest reason — flowing through accept_gate (build-
gated) and refix_envelope (re-fix) as accept_reason.

Driven via subprocess exactly as the L0 engine runs a script node, matching
every sibling harness in this directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"

_HELD_MARKER = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"

_NONPARTICIPATION_REASON = "the tests never exercise the deliverable"
_PRIOR_PASSES_REASON = (
    "the tests pass on inventory.py as it was before this change, "
    "so they do not test the change"
)

_RESTOCK_INVENTORY = "def restock(item, n):\n    return n + 1\n"
_RESTOCK_TESTS_BODY = (
    "from inventory import restock\n"
    "def test_restock():\n"
    "    assert restock('x', 2) == 3\n"
)


def _node(script: str, deps: dict[str, Any], input_data: str = "") -> dict[str, Any]:
    """One script node, as the engine runs it."""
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


def _sub_ensemble_response(terminal_text: str) -> str:
    return json.dumps(
        {
            "ensemble": "x",
            "status": "completed",
            "results": {"out": {"response": terminal_text, "status": "success"}},
        }
    )


def _build_gated(
    code_writer: str,
    tests_writer: str,
    requirement: str,
    *,
    workspace_file: str = "inventory.py",
    workspace_body: str = _RESTOCK_INVENTORY,
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """gather -> executor -> judge -> accept_gate -> envelope, all real."""
    context = (
        f"assistant: [read {workspace_file}]\n"
        + "".join(f"  {line}\n" for line in workspace_body.splitlines())
        + "".join(
            f"assistant: [read {name}]\n"
            + "".join(f"  {line}\n" for line in body.splitlines())
            for name, body in (extra_files or {}).items()
        )
        + f"\n\nCurrent request: {requirement}"
    )
    return _chain(code_writer, tests_writer, context)


def _chain(code_writer: str, tests_writer: str, context: str) -> dict[str, Any]:
    gather = _node(
        "accept_gather.py",
        {
            "code_writer": _dep(_sub_ensemble_response(code_writer)),
            "test_writer": _dep(_sub_ensemble_response(tests_writer)),
        },
        input_data=context,
    )
    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    accept_gate = _node(
        "accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)}
    )
    envelope = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep(_sub_ensemble_response(code_writer)),
            "executor": _dep(executor),
            "accept_gate": _dep(accept_gate),
        },
    )
    return {
        "gather": gather,
        "executor": executor,
        "judge": judge,
        "accept_gate": accept_gate,
        "envelope": envelope,
    }


# --- the issue's own reproduction table (target_file shapes) --------------


@pytest.mark.parametrize(
    ("label", "requirement"),
    [
        ("no target file named", "fix restock so it adds two"),
        ("wrong-named target file", "fix restock so it adds two, in helpers.py"),
    ],
)
def test_workspace_satisfied_tests_no_longer_accept_wrong_code(
    label: str, requirement: str
) -> None:
    """The issue's table: with inventory.py in the workspace and the
    requirement naming no file, or a DIFFERENT file, the tests are satisfied
    by the workspace regardless of the deliverable — a wrong function used
    to ship on both shapes."""
    result = _build_gated(
        code_writer="```python\ndef restock(item, n):\n    return n\n```\n",  # wrong
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement=requirement,
    )

    assert result["executor"]["tests_pass"] is True, label
    assert result["accept_gate"]["accept"] is False, label
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON, label
    assert result["envelope"]["diagnostics"]["accept"] is False, label


def test_workspace_satisfied_tests_no_longer_accept_wrong_code_nested() -> None:
    """#184 mechanism 2's interaction with #171: the issue's table
    generalizes to a nested workspace file AND a nested (but different)
    named target — the control must shadow the target's REAL nested
    destination, not a flat basename copy that would leave todo/storage.py
    (what the tests actually import) untouched either way."""
    result = _build_gated(
        code_writer="```python\ndef restock(item, n):\n    return n\n```\n",  # wrong
        tests_writer=(
            "```python\nfrom todo.storage import restock\n"
            "def test_restock():\n    assert restock('x', 2) == 3\n```\n"
        ),
        requirement="fix restock so it adds two, in todo/helpers.py",
        workspace_file="todo/storage.py",
        workspace_body=_RESTOCK_INVENTORY,
    )

    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON
    assert result["envelope"]["diagnostics"]["accept"] is False


@pytest.mark.parametrize(
    ("label", "junk_code"),
    [
        ("assignment-only", "x = 1"),
        ("wrong-function", "def restock(item, n):\n    return n"),
        ("comment-only", "# TODO: later"),
    ],
)
def test_workspace_satisfied_tests_no_longer_accept_junk_content(
    label: str, junk_code: str
) -> None:
    """The issue's junk-content sweep, target_file unnamed."""
    result = _build_gated(
        code_writer=f"```python\n{junk_code}\n```\n",
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two",
    )

    assert result["executor"]["tests_pass"] is True, label
    assert result["accept_gate"]["accept"] is False, label
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON, label


def test_workspace_satisfied_junk_with_a_named_target_file_also_refuses() -> None:
    """The +1 integration test: both dimensions together (junk content AND
    a named-but-wrong target file), proving the two compose."""
    result = _build_gated(
        code_writer="```python\n# TODO: later\n```\n",
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two, in helpers.py",
    )

    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON


def test_the_genuinely_wrong_target_file_shape_is_unaffected() -> None:
    """The issue's third row: naming the REAL target file shadows it with
    the wrong code, so the workspace's own copy is gone and the tests fail
    honestly — this shape was never broken and must stay a plain test
    failure, not a participation refusal."""
    result = _build_gated(
        code_writer="```python\ndef restock(item, n):\n    return n\n```\n",
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two, in inventory.py",
    )

    assert result["executor"]["tests_pass"] is False
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] != _NONPARTICIPATION_REASON


# --- the import-dialect wrong-accept set (killed the static rule) ---------


def test_import_module_then_attribute_call_refuses_junk() -> None:
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer=(
            "```python\nimport inventory\n"
            "def test_restock():\n    assert inventory.restock('x', 2) == 3\n```\n"
        ),
        requirement="fix restock",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON


def test_aliased_import_refuses_junk() -> None:
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer=(
            "```python\nimport inventory as inv\n"
            "def test_restock():\n    assert inv.restock('x', 2) == 3\n```\n"
        ),
        requirement="fix restock",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON


def test_star_import_refuses_junk() -> None:
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer=(
            "```python\nfrom inventory import *\n"
            "def test_restock():\n    assert restock('x', 2) == 3\n```\n"
        ),
        requirement="fix restock",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON


def test_facade_reexport_refuses_junk() -> None:
    """Two workspace files: inventory.py (the real implementation) and
    facade.py (re-exporting it) — tests import from the facade, never the
    inventory module by name."""
    context = (
        "assistant: [read inventory.py]\n"
        + "".join(f"  {line}\n" for line in _RESTOCK_INVENTORY.splitlines())
        + "assistant: [read facade.py]\n"
        "  from inventory import restock\n"
        "\n\nCurrent request: fix restock"
    )
    gather = _node(
        "accept_gather.py",
        {
            "code_writer": _dep(_sub_ensemble_response("```python\nx = 1\n```\n")),
            "test_writer": _dep(
                _sub_ensemble_response(
                    "```python\nfrom facade import restock\n"
                    "def test_restock():\n    assert restock('x', 2) == 3\n```\n"
                )
            ),
        },
        input_data=context,
    )
    assert len(gather["workspace"]) == 2
    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    accept_gate = _node(
        "accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)}
    )

    assert executor["tests_pass"] is True
    assert accept_gate["accept"] is False
    assert accept_gate["reason"] == _NONPARTICIPATION_REASON


def test_injected_import_diversion_refuses_junk() -> None:
    """The self-inflicted shape (WA-2b): tests reference the workspace's
    name bare, with no import at all — accept_gather's OWN injector adds
    one. Distinct from the accept_gather-level pin (which proves the
    injector no longer diverts a name the CANDIDATE defines): here the
    candidate does NOT define the name, so injection still (correctly)
    happens, and the ablation is what has to catch the resulting
    non-participation."""
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer=(
            "```python\ndef test_restock():\n    assert restock('x', 2) == 3\n```\n"
        ),
        requirement="fix restock",
    )
    assert "from inventory import restock" in result["gather"]["tests"]
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON


def _executor_with_env(
    gathered: dict[str, Any], env_overrides: dict[str, str]
) -> dict[str, Any]:
    """The executor driven directly, with environment overrides — for
    exercising the budget knobs (LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT /
    _BUDGET), which ``_node`` has no way to thread through."""
    payload = json.dumps({"dependencies": {"gather": _dep(gathered)}})
    env = {**os.environ, **env_overrides}
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "accept_executor.py")],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_control_runs_for_unittest_testcase_suites() -> None:
    """F1 (review, BLOCKER): ``_enumerate_tests`` returns ``None`` for ANY
    nested ``test_*`` def, including every TestCase method — so this shape
    takes ``_run_sandboxed``'s legacy single-run branch, which used to
    hardcode ``participates=True`` unconditionally. The whole junk sweep
    above ships verbatim in the TestCase dialect, and it is a common one
    (9/55 recorded live suites, per review)."""
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer=(
            "```python\nimport unittest\nimport inventory\n"
            "class TestRestock(unittest.TestCase):\n"
            "    def test_restock(self):\n"
            "        self.assertEqual(inventory.restock('x', 2), 3)\n```\n"
        ),
        requirement="fix restock",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _NONPARTICIPATION_REASON


# --- held-round and re-fix: the routes the adequacy seam cannot see -------


def test_held_round_ablation_still_refuses_a_workspace_satisfied_junk_code() -> None:
    """Held-round participation pin: accept_gate._resolve_adequacy carries
    round 1's verdict unconditionally on a held round (no judge seat on
    this route), so the executor's ablation is the ONLY seam that can catch
    a non-participating candidate here."""
    context = "assistant: [read inventory.py]\n" + "".join(
        f"  {line}\n" for line in _RESTOCK_INVENTORY.splitlines()
    )
    held_input = (
        context
        + "\n\nCurrent request: fix restock\n\n"
        + _HELD_MARKER
        + "\n```python\n"
        + _RESTOCK_TESTS_BODY
        + "```"
    )
    gather = _node(
        "accept_gather.py",
        {"code_writer": _dep(_sub_ensemble_response("```python\nx = 1\n```\n"))},
        input_data=held_input,
    )
    assert gather["held"] is True

    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    assert executor["tests_pass"] is True

    accept_gate = _node(
        "accept_gate.py", {"executor": _dep(executor), "gather": _dep(gather)}
    )
    assert accept_gate["tests_adequate"] is True  # carried, per #100
    assert accept_gate["accept"] is False
    assert accept_gate["reason"] == _NONPARTICIPATION_REASON


def test_refix_ablation_refuses_junk_against_an_unrelated_visible_test() -> None:
    """Re-fix participation pin: refix_envelope's own accept formula has no
    adequacy seat at all (``tests_pass and candidate_present and not
    inert``) — this is the other route accept_gate cannot see."""
    selected = {
        "requirement": "fix calc.py",
        "code": "x = 1\n",
        "tests": "def test_unrelated():\n    assert 1 + 1 == 2\n",
        "target_file": "calc.py",
        "edit_kind": "model",
        "smoke_only": False,
    }
    executor = _node("accept_executor.py", {"select": _dep(selected)})
    assert executor["tests_pass"] is True

    envelope = _node(
        "refix_envelope.py", {"select": _dep(selected), "executor": _dep(executor)}
    )
    assert envelope["diagnostics"]["accept"] is False
    assert envelope["diagnostics"]["accept_reason"] == _NONPARTICIPATION_REASON


# --- healthy shapes still accept (the over-refusal direction) -------------


def test_a_healthy_build_that_genuinely_exercises_the_deliverable_still_accepts() -> (
    None
):
    result = _build_gated(
        code_writer="```python\ndef restock(item, n):\n    return n + 1\n```\n",
        tests_writer=(
            "```python\nfrom solution import restock\n"
            "def test_restock():\n    assert restock('x', 2) == 3\n```\n"
        ),
        requirement="write restock in solution.py",
        workspace_file="",
        workspace_body="",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is True
    assert result["accept_gate"]["reason"] != _NONPARTICIPATION_REASON


def test_a_mutation_pattern_test_where_the_deliverable_is_the_mutator_accepts() -> None:
    """adequacy_check's own documented mutation-pattern shape: the compared
    name is call-free but was passed to a real call earlier in the same
    test body — the deliverable IS what mutates it, so an empty-code
    control cannot reproduce the pass."""
    result = _build_gated(
        code_writer=(
            "```python\ndef add_todo(todos, item):\n    todos.append(item)\n```\n"
        ),
        tests_writer=(
            "```python\nfrom solution import add_todo\n"
            "def test_add_todo():\n"
            "    todos = []\n"
            "    add_todo(todos, 'x')\n"
            "    assert todos == ['x']\n```\n"
        ),
        requirement="write add_todo in solution.py",
        workspace_file="",
        workspace_body="",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is True


def test_write_tests_shape_skips_the_ablation_on_empty_code() -> None:
    """#98: write-tests turns carry code: "" by design — an ablation there
    is vacuous (there is nothing to prove necessary) and would refuse every
    write-tests turn.

    Doctrine 11 (pin the harm, not the mechanism): this fixture's real run
    is ALREADY code="" — the tests pass against nothing but the workspace.
    Confirmed by hand: a mutant that removes the emptiness check (calling
    the ablation unconditionally, ``run_control = True``) makes the control
    run the identical ``code=""`` call the real run already made, which
    also passes — so it reports non-participation and the turn is wrongly
    refused (red on the assertions below). This pin therefore already
    flips under THAT mutant, constructed so it does; it is deliberately
    silent to the OTHER mutant (the control disabled everywhere), which
    happens to look identical to the correct skip-on-empty behavior from
    this fixture alone — that regression is the budget pin's job, rewritten
    (below) to require a workspace-satisfied junk deliverable be caught."""
    gathered: dict[str, Any] = {
        "requirement": "write tests for restock",
        "code": "",
        "tests": _RESTOCK_TESTS_BODY,
        "workspace": {"inventory.py": _RESTOCK_INVENTORY},
        "target_file": "",
    }
    executor = _node(
        "accept_executor.py",
        {"gather": _dep(gathered)},
        input_data=str(gathered["requirement"]),
    )
    assert executor["tests_pass"] is True
    assert executor["participates"] is True
    assert executor.get("participation_reason", "") == ""


# --- budget accounting -----------------------------------------------------

_ABLATION_BUDGET_REASON = (
    "the runtime ablation control could not run within the aggregate budget"
)


def test_the_control_child_is_counted_inside_the_aggregate_budget() -> None:
    """The control is one extra child inside _run_children's aggregate wall
    budget, not an unbounded add-on: a workspace-satisfied junk deliverable
    must still be CAUGHT (participates False) well inside the budget on an
    ordinary turn.

    Doctrine 11 (pin the harm, not the mechanism): the prior version of
    this pin asserted ``participates is True`` over a genuinely-necessary
    deliverable, which stays green whether or not the control ever runs —
    if the control never spawns, ``participation_reason`` stays "" and
    ``participates`` defaults True regardless. Confirmed by hand: patching
    accept_executor.py's ``run_control = bool(code.strip())`` line to
    ``run_control = False`` (the control never spawns) left the OLD
    assertions green. This version asserts the OUTCOME the control exists
    to produce instead, and the same mutant flips it red (measured):
    without a control run, a workspace-satisfied junk deliverable would
    wrongly report ``participates: True``."""
    start = time.monotonic()
    result = _node(
        "accept_executor.py",
        {
            "gather": _dep(
                {
                    "requirement": "fix restock so it adds two",
                    "code": "x = 1",
                    "tests": _RESTOCK_TESTS_BODY,
                    "workspace": {"inventory.py": _RESTOCK_INVENTORY},
                    "target_file": "",
                }
            )
        },
    )
    elapsed = time.monotonic() - start
    assert result["tests_pass"] is True
    assert result["participates"] is False, (
        "the control must catch the workspace-satisfied junk deliverable"
    )
    assert result["participation_reason"] == _NONPARTICIPATION_REASON
    assert elapsed < 10, "the control must not meaningfully slow an ordinary turn"


def test_a_budget_overrun_on_the_last_child_fails_closed_not_silently_accepts() -> None:
    """F2 (review, BLOCKER — replaces the prior inert budget pin M2
    flagged, which passed whether or not the control ever ran). The
    aggregate-budget check happens BEFORE spawning each child, so a child
    that overruns AFTER the last pre-spawn check leaves ``failures`` empty:
    the loop reports a clean pass, and the control's own budget guard then
    skips it too. Silently defaulting ``participates=True`` there is a
    wrong-accept with no evidence behind it — the fix is to fail CLOSED,
    naming the budget honestly (never the generic participation reason,
    which would claim a verdict never reached)."""
    tests = "import time\ndef test_a():\n    time.sleep(0.5)\n    assert True\n"
    gathered = {
        "requirement": "junk",
        "code": "x = 1",
        "tests": tests,
        "workspace": {},
        "target_file": "",
    }
    result = _executor_with_env(
        gathered,
        {
            "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "5",
            "LLM_ORC_ACCEPT_EXECUTOR_BUDGET": "0.2",
        },
    )
    assert result["tests_pass"] is True, "the real (single) child genuinely passed"
    assert result["participates"] is False, "starved must never default to a pass"
    assert result["participation_reason"] == _ABLATION_BUDGET_REASON


# --- F3: the control must empty the destination, not keep the stale copy --
#
# Keeping the workspace's stale copy of the target file at the destination
# (skipping the shadow write rather than shadowing with empty bytes) answers
# "was this necessary GIVEN WHAT THE CLIENT ALREADY HAS" — the brief's own
# wording is "the deliverable's bytes ABSENT FROM EVERY DESTINATION they were
# written to", which includes the target-file shadow. Two real recorded live
# turns (arm0-run2/turn-07 todo.py, 138-arm0-calibration/turn-L2 ledger.py)
# are additive edits: the covered function is unchanged, the deliverable adds
# a genuinely new one the suite does not cover. Keeping the stale copy at the
# destination wrongly refused both.


def test_additive_edit_whose_tests_only_cover_the_unchanged_half_now_refuses() -> None:
    """F3 (review, wrong-reject) was this shape: the deliverable adds a NEW
    function alongside the unchanged, already-covered one, and the suite only
    exercises the old function. #171 kept it accepted, because emptying the
    destination (the control it shipped) makes the suite fail whatever the
    edit did. #84 inverts the verdict: the tests pass on the file as it was,
    so they do not test the change, and the retry regenerates them. The
    empty control above stays, and still runs first."""
    stale = "def restock(item, n):\n    return n + 1\n"
    additive = (
        "def restock(item, n):\n    return n + 1\ndef audit(item):\n    return item\n"
    )
    result = _build_gated(
        code_writer=f"```python\n{additive}\n```\n",
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="add audit() to inventory.py",
        workspace_file="inventory.py",
        workspace_body=stale,
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _PRIOR_PASSES_REASON


def test_additive_edit_whose_tests_call_the_new_function_accepts() -> None:
    """The same edit with a test that calls the new function: it fails on
    the file as it was (no `audit`), passes on the edit, and ships."""
    stale = "def restock(item, n):\n    return n + 1\n"
    additive = (
        "def restock(item, n):\n    return n + 1\ndef audit(item):\n    return item\n"
    )
    result = _build_gated(
        code_writer=f"```python\n{additive}\n```\n",
        tests_writer=(
            "```python\nfrom inventory import restock, audit\n"
            "def test_restock():\n    assert restock('x', 2) == 3\n"
            "def test_audit():\n    assert audit('x') == 'x'\n```\n"
        ),
        requirement="add audit() to inventory.py",
        workspace_file="inventory.py",
        workspace_body=stale,
    )
    assert result["executor"]["tests_pass"] is True
    assert result["executor"]["participates"] is True
    assert result["accept_gate"]["accept"] is True


def test_byte_identical_resubmission_now_refuses() -> None:
    """F3 sibling (#171's own pin said it still accepts: emptying the
    destination makes any real content differ from it). #84 refuses it, and
    with its own reason: the build changed nothing, so no test can fail on
    the prior."""
    same = "def restock(item, n):\n    return n + 1\n"
    result = _build_gated(
        code_writer=f"```python\n{same}\n```\n",
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two, in inventory.py",
        workspace_file="inventory.py",
        workspace_body=same,
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _UNCHANGED_INVENTORY_REASON


# --- named bounds (documented, not fixed) ----------------------------------


def test_named_bound_control_granularity_can_diverge_from_per_test_isolation() -> None:
    """NAMED BOUND (#171 review F4, MAJOR — documented, not fixed). The
    ablation control always runs as ONE combined process; the real suite
    runs per-test isolated (a fresh subprocess, fresh workspace copy, per
    test). A workspace module with cross-test state can pass every test
    when isolated (the real run's granularity) yet fail when the SAME tests
    run together in one process (the control's granularity) for a reason
    that has nothing to do with the deliverable — the control then reads
    "necessary" and non-participating junk ships. Measured live rate: 0/46
    recorded turns hit this shape; matching granularity would cost one
    extra per-test-isolated subprocess SET on every ablation run for a
    divergence not yet observed live, so the bound is recorded here rather
    than closed (design doc: "Named bound" section)."""
    context = (
        "assistant: [read counter.py]\n"
        "  _state = {'n': 0}\n"
        "  def next_id():\n"
        "      _state['n'] += 1\n"
        "      return _state['n']\n"
        "\n\nCurrent request: fix next_id"
    )
    gather = _node(
        "accept_gather.py",
        {
            "code_writer": _dep(_sub_ensemble_response("```python\nx = 1\n```\n")),
            "test_writer": _dep(
                _sub_ensemble_response(
                    "```python\nimport counter\n"
                    "def test_first_id():\n    assert counter.next_id() == 1\n"
                    "def test_second_id():\n    assert counter.next_id() == 1\n```\n"
                )
            ),
        },
        input_data=context,
    )
    executor = _node("accept_executor.py", {"gather": _dep(gather)})

    # real run: per-test isolated, each test gets a FRESH counter.py — both pass
    assert executor["tests_pass"] is True
    # the combined control's own cross-test state leak makes it fail for a
    # reason unrelated to the (junk) deliverable — documented, not closed
    assert executor["participates"] is True


def test_named_bound_a_length_only_assert_cannot_distinguish_content() -> None:
    """NAMED BOUND (design brief "Conditions and bounds": the ablation
    proves the deliverable's BYTES were necessary, not that any particular
    behavior was observed). A suite asserting only
    ``len(open('solution.py').read()) > 0`` passes the control with junk
    content too — any non-empty content differs from an empty control, so
    necessity is "proven" without the test ever checking what the content
    IS. Review M1: measured to flip junk from refused to accepted."""
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer=(
            "```python\n"
            "def test_solution_is_non_empty():\n"
            "    assert len(open('solution.py').read()) > 0\n"
            "```\n"
        ),
        requirement="write something",
        workspace_file="",
        workspace_body="",
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is True


def test_named_bound_load_granularity_ships_wrong_code_via_a_workspace_module() -> None:
    """NAMED BOUND (#171 round 2 review, F-3 — documented, not fixed).
    Participation is decided at module-LOAD granularity: any top-level
    ``from solution import X`` in the tests makes the control fail on
    ImportError alone, proving "necessity" for the wrong reason — even
    when every ASSERTION in the tests actually routes through a workspace
    module instead of the name that was imported.

    Repro: solution.py's ``discount`` is wrong (always 0) and never
    called; the one real assertion calls ``pricing.discount`` — a
    correct, separate workspace module. The control (solution.py emptied)
    fails at ``from solution import discount`` before the real assertion
    ever runs, so the control "fails" and the wrong deliverable ships."""
    pricing = "def discount(price, pct):\n    return price - price * pct / 100\n"
    result = _build_gated(
        code_writer="```python\ndef discount(price, pct):\n    return 0\n```\n",
        tests_writer=(
            "```python\nfrom solution import discount\nimport pricing\n"
            "def test_d():\n    assert pricing.discount(200, 10) == 180\n```\n"
        ),
        requirement="fix discount",
        workspace_file="pricing.py",
        workspace_body=pricing,
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is True


# --- #84: on an edit the round's tests must fail against the file as it was


_CAPTURES = Path(__file__).parent / "edit_gate_captures"
_TODO_PRIOR_PASSES_REASON = (
    "the tests pass on todo.py as it was before this change, "
    "so they do not test the change"
)
_UNCHANGED_INVENTORY_REASON = (
    "the build left inventory.py exactly as it was, so there is no change to accept"
)
_UPDATE_TODO = "update todo.py to persist todos using storage.py"


def _capture(name: str) -> str:
    return (_CAPTURES / name).read_text(encoding="utf-8")


def _as_fence(text: str) -> str:
    return f"```python\n{text}\n```\n"


# (record, prior, shipped, tests): each shipped todo.py imports save_todos and
# load_todos from storage, then redefines both to call themselves. The
# records do not keep the round's tests; each suite calls only what the
# prior file already had, which is the shape the gate shipped.
_RECURSIVE_CAPTURES = [
    pytest.param(
        "arm0_run2",
        "from todo import complete_todo\n"
        "def test_complete():\n"
        "    items = ['a']\n"
        "    complete_todo(items, 0)\n"
        "    assert items[0] == '\u2705 a'\n",
        id="2026-07-14-arm0-run2-turn-7",
    ),
    pytest.param(
        "ladder1",
        "from todo import add_todo\n"
        "def test_add():\n"
        "    items = []\n"
        "    add_todo(items, 'a')\n"
        "    assert items == ['a']\n",
        id="2026-11-28-ladder-1-turn-7",
    ),
    pytest.param(
        "ladder3",
        "from todo import add_todo, complete_todo\n"
        "def test_complete():\n"
        "    items = []\n"
        "    add_todo(items, 'a')\n"
        "    complete_todo(items, 0)\n"
        "    assert items == ['a (done)']\n",
        id="2026-11-28-ladder-3-turn-7",
    ),
]


@pytest.mark.parametrize(("record", "tests"), _RECURSIVE_CAPTURES)
def test_the_recursive_storage_edits_that_shipped_now_refuse(
    record: str, tests: str
) -> None:
    """The captured wrong accepts: the shipped todo.py redefines save_todos
    and load_todos to call themselves. The round's tests only call what the
    prior file already had, so they pass on the prior and prove nothing
    about the edit."""
    result = _build_gated(
        code_writer=_as_fence(_capture(f"{record}_shipped.txt")),
        tests_writer=_as_fence(tests),
        requirement=_UPDATE_TODO,
        workspace_file="todo.py",
        workspace_body=_capture(f"{record}_prior.txt"),
        extra_files={"storage.py": _capture(f"{record}_storage.txt")},
    )

    assert result["gather"]["prior_status"] == "known"
    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["executor"]["participates"] is False
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _TODO_PRIOR_PASSES_REASON
    assert result["envelope"]["diagnostics"]["accept"] is False


_LEDGER_PRIOR = "def balance(entries):\n    return sum(entries)\n"
_LEDGER_FIXED = (
    "def balance(entries):\n"
    "    if not entries:\n"
    "        raise ValueError('no entries')\n"
    "    return sum(entries)\n"
)


def _ledger_round(tests: str) -> dict[str, Any]:
    return _build_gated(
        code_writer=_as_fence(_LEDGER_FIXED),
        tests_writer=_as_fence(tests),
        requirement="fix the bugs in ledger.py",
        workspace_file="ledger.py",
        workspace_body=_LEDGER_PRIOR,
    )


def test_a_correct_edit_with_tests_of_the_old_behaviour_refuses() -> None:
    """The 2026-08-16 ledger turn: the edit is right, the suite covers only
    what the old file already did. Refused once, so the retry can write
    tests of the change."""
    result = _ledger_round(
        "from ledger import balance\n"
        "def test_balance():\n    assert balance([3, 4]) == 7\n"
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == (
        "the tests pass on ledger.py as it was before this change, "
        "so they do not test the change"
    )


def test_the_same_edit_with_a_test_of_the_fix_accepts() -> None:
    result = _ledger_round(
        "import pytest\n"
        "from ledger import balance\n"
        "def test_balance():\n    assert balance([3, 4]) == 7\n"
        "def test_empty_raises():\n"
        "    with pytest.raises(ValueError):\n"
        "        balance([])\n"
    )
    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["accept_gate"]["accept"] is True, result["accept_gate"]["reason"]


def test_a_new_file_is_checked_against_nothing_and_still_accepts() -> None:
    """The control needs a known before. A file the conversation never read
    or wrote is new, whatever the tests call."""
    result = _build_gated(
        code_writer=_as_fence(_LEDGER_PRIOR),
        tests_writer=_as_fence(
            "from ledger import balance\n"
            "def test_balance():\n    assert balance([3, 4]) == 7\n"
        ),
        requirement="write ledger.py with a balance function",
        workspace_file="inventory.py",
        workspace_body=_RESTOCK_INVENTORY,
    )
    assert result["gather"]["prior_status"] == "new"
    assert result["accept_gate"]["accept"] is True, result["accept_gate"]["reason"]


def _unknown_reason(name: str) -> str:
    return f"{name} exists but was not read whole, so the tests cannot be checked"


_COVERS_OLD_ONLY = (
    "from ledger import balance\ndef test_balance():\n    assert balance([3, 4]) == 7\n"
)


@pytest.mark.parametrize(
    "context",
    [
        pytest.param(
            "assistant: [globbed py]\n  /work/proj/ledger.py\n  /work/proj/other.py\n"
            "\n\nCurrent request: fix the bugs in ledger.py",
            id="listed-but-never-read",
        ),
        pytest.param(
            "assistant: [read ledger.py]\n  def balance(entries):\n"
            "      return sum(entries)\n"
            "assistant: [read ledger.py (truncated)]\n  def balance(entries):\n"
            "\n\nCurrent request: fix the bugs in ledger.py",
            id="last-rendering-truncated",
        ),
    ],
)
def test_an_edit_target_that_was_not_read_whole_refuses_with_its_own_reason(
    context: str,
) -> None:
    """Keeping only the empty control here is what shipped the captured
    shape, so an unknown before refuses. The reason names the basename."""
    result = _chain(_as_fence(_LEDGER_FIXED), _as_fence(_COVERS_OLD_ONLY), context)

    assert result["gather"]["prior_status"] == "unknown"
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == (
        "ledger.py exists but was not read whole, so the tests cannot be "
        "checked against it"
    )
    assert "/work" not in json.dumps(result)


_SLOW_PRIOR_TESTS = (
    "import time\n"
    "import todo\n"
    "def test_value():\n"
    "    if todo.SLOW:\n"
    "        time.sleep(30)\n"
    "    assert todo.VALUE == 1\n"
)


def _gathered(code: str, tests: str, prior: str, **more: Any) -> dict[str, Any]:
    return {
        "requirement": "update todo.py",
        "code": code,
        "tests": tests,
        "workspace": {"todo.py": prior},
        "target_file": "todo.py",
        "target_path": "todo.py",
        "prior_status": "known",
        **more,
    }


def test_a_prior_control_that_times_out_is_inconclusive_and_refuses() -> None:
    """An edit whose purpose is to fix a hang always refuses: the file as it
    was never finishes, and a run that never finished is not a failing
    test."""
    result = _executor_with_env(
        _gathered(
            "SLOW = False\nVALUE = 1\n", _SLOW_PRIOR_TESTS, "SLOW = True\nVALUE = 1\n"
        ),
        {"LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "1"},
    )
    assert result["tests_pass"] is True
    assert result["participates"] is False
    assert result["participation_reason"] == (
        "the check of the tests against todo.py as it was did not finish"
    )


def test_a_spent_budget_fails_the_prior_control_closed() -> None:
    """F2 again for the second control: it starts only before the deadline.
    The empty control burns the budget here (the test sleeps only when the
    edit's own name is missing), so the prior control never starts. It must
    not default to a pass, and it must not run late."""
    tests = (
        "import time\n"
        "import todo\n"
        "def test_value():\n"
        "    if not hasattr(todo, 'NEW'):\n"
        "        time.sleep(1.5)\n"
        "    assert todo.VALUE == 1\n"
    )
    result = _executor_with_env(
        _gathered("NEW = 1\nVALUE = 1\n", tests, "VALUE = 1\n"),
        {
            "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "5",
            "LLM_ORC_ACCEPT_EXECUTOR_BUDGET": "0.8",
        },
    )
    assert result["tests_pass"] is True
    assert result["participates"] is False
    assert result["participation_reason"] == _ABLATION_BUDGET_REASON


def test_the_testcase_dialect_gets_the_prior_control_too() -> None:
    """Nested test methods take the single-run branch; it needs the same
    second control."""
    old_only = (
        "import unittest\nimport inventory\n"
        "class TestRestock(unittest.TestCase):\n"
        "    def test_restock(self):\n"
        "        self.assertEqual(inventory.restock('x', 2), 3)\n"
    )
    new_too = old_only + (
        "    def test_audit(self):\n"
        "        self.assertEqual(inventory.audit('x'), 'x')\n"
    )
    shipped = (
        "def restock(item, n):\n    return n + 1\ndef audit(item):\n    return item\n"
    )

    def run(tests: str) -> dict[str, Any]:
        return _build_gated(
            code_writer=_as_fence(shipped),
            tests_writer=_as_fence(tests),
            requirement="add audit() to inventory.py",
            workspace_file="inventory.py",
            workspace_body=_RESTOCK_INVENTORY,
        )

    refused = run(old_only)
    assert refused["executor"]["tests_pass"] is True
    assert refused["accept_gate"]["accept"] is False
    assert refused["accept_gate"]["reason"] == _PRIOR_PASSES_REASON

    accepted = run(new_too)
    assert accepted["executor"]["tests_pass"] is True
    assert accepted["accept_gate"]["accept"] is True


def test_an_unchanged_candidate_refuses_with_its_own_reason() -> None:
    """The recorded probe turn 2: the ask repeats a change turn 1 already
    wrote, so the build returns the file as it is. No test can fail on a
    prior equal to the candidate, so the round says so instead of running a
    control that cannot give another answer."""
    same = "VALUE = 1\n"
    gathered = _gathered(
        same, "import todo\ndef test_value():\n    assert todo.VALUE == 1\n", same
    )
    result = _node("accept_executor.py", {"gather": _dep(gathered)})

    assert result["tests_pass"] is True
    assert result["participates"] is False
    assert result["participation_reason"] == (
        "the build left todo.py exactly as it was, so there is no change to accept"
    )
    assert result["candidate_unchanged"] is True


def test_a_candidate_differing_only_in_trailing_newlines_is_unchanged() -> None:
    """Trailing whitespace is ignored: gather strips the prior's body, so a
    file read back and one written differ by it for no reason."""
    same = "def restock(item, n):\n    return n + 1"
    result = _build_gated(
        code_writer=_as_fence(same + "\n\n\n"),
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two, in inventory.py",
        workspace_file="inventory.py",
        workspace_body=same,
    )
    assert result["accept_gate"]["reason"] == _UNCHANGED_INVENTORY_REASON


def test_a_candidate_that_differs_in_content_is_not_unchanged() -> None:
    same = "def restock(item, n):\n    return n + 1\n"
    result = _build_gated(
        code_writer=_as_fence(same + "# a comment\n"),
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two, in inventory.py",
        workspace_file="inventory.py",
        workspace_body=same,
    )
    assert result["accept_gate"]["reason"] == _PRIOR_PASSES_REASON


def test_the_prior_is_also_the_solution_module_in_the_control() -> None:
    """Tests that import the candidate as `solution` see the prior there in
    the control, as they see the candidate in the real run."""
    same = "def restock(item, n):\n    return n + 1\n"
    result = _build_gated(
        code_writer=_as_fence(same + "def audit(item):\n    return item\n"),
        tests_writer=_as_fence(
            "from solution import restock\n"
            "def test_restock():\n    assert restock('x', 2) == 3\n"
        ),
        requirement="add audit() to inventory.py",
        workspace_file="inventory.py",
        workspace_body=same,
    )
    assert result["executor"]["tests_pass"] is True
    assert result["accept_gate"]["reason"] == _PRIOR_PASSES_REASON


def test_a_removal_refuses_on_the_surface_not_on_the_prior_control() -> None:
    """A dropped public name is refused first, alone, whatever the tests
    would say about the file as it was."""
    prior = (
        "def add_todo(todos, item):\n    todos.append(item)\n"
        "def list_todos(t):\n    return t\n"
    )
    shipped = "def add_todo(todos, item):\n    todos.append(item)\n"
    result = _build_gated(
        code_writer=_as_fence(shipped),
        tests_writer=_as_fence(
            "from todo import add_todo\n"
            "def test_add():\n    t = []\n    add_todo(t, 'a')\n    assert t == ['a']\n"
        ),
        requirement="remove list_todos from todo.py",
        workspace_file="todo.py",
        workspace_body=prior,
    )
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == (
        "the deliverable for todo.py no longer defines list_todos; "
        "an edit must ship the whole updated file"
    )


def test_a_held_round_whose_tests_pass_on_the_prior_refuses() -> None:
    """The held code-only round has no test-writer, and its held tests were
    never checked against the prior. It gets the same control."""
    context = "assistant: [read inventory.py]\n" + "".join(
        f"  {line}\n" for line in _RESTOCK_INVENTORY.splitlines()
    )
    held_input = (
        context
        + "\n\nCurrent request: fix restock, in inventory.py\n\n"
        + _HELD_MARKER
        + "\n```python\n"
        + _RESTOCK_TESTS_BODY
        + "```"
    )
    gather = _node(
        "accept_gather.py",
        {
            "code_writer": _dep(
                _sub_ensemble_response(
                    _as_fence(_RESTOCK_INVENTORY + "def audit(i):\n    return i\n")
                )
            )
        },
        input_data=held_input,
    )
    assert gather["held"] is True

    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    accept_gate = _node(
        "accept_gate.py", {"executor": _dep(executor), "gather": _dep(gather)}
    )
    assert executor["tests_pass"] is True
    assert accept_gate["accept"] is False
    assert accept_gate["reason"] == _PRIOR_PASSES_REASON


def test_an_existing_tests_round_skips_the_prior_control() -> None:
    """The user's own tests are the spec and are checked against the
    unshadowed file elsewhere; a flake of them on the prior must not
    discard it. Here they pass on the prior and on the edit, and the round
    still participates."""
    gathered = _gathered(
        "VALUE = 1\n",
        "import todo\ndef test_value():\n    assert todo.VALUE == 1\n",
        "VALUE = 1\n",
        existing_tests=True,
    )
    result = _node("accept_executor.py", {"gather": _dep(gathered)})

    assert result["tests_pass"] is True
    assert result["participates"] is True


def test_a_tests_only_round_skips_the_prior_control() -> None:
    """Empty code: the tests must pass against unchanged code."""
    gathered = _gathered(
        "",
        "import todo\ndef test_value():\n    assert todo.VALUE == 1\n",
        "VALUE = 1\n",
        target_file="",
        target_path="",
    )
    result = _node("accept_executor.py", {"gather": _dep(gathered)})

    assert result["tests_pass"] is True
    assert result["participates"] is True


def test_a_re_fix_round_has_no_prior_status_and_keeps_its_verdict() -> None:
    """The re-fix route's selected input carries no prior_status, so the
    control stays off: a smoke-only round asserts the prior's own names and
    passes on the prior by construction."""
    selected = {
        "requirement": "fix calc.py",
        "code": "def add(a, b):\n    return a + b\n",
        "tests": "from calc import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        "workspace": {"calc.py": "def add(a, b):\n    return a - b\n"},
        "target_file": "calc.py",
        "edit_kind": "model",
        "smoke_only": False,
    }
    executor = _node("accept_executor.py", {"select": _dep(selected)})
    envelope = _node(
        "refix_envelope.py", {"select": _dep(selected), "executor": _dep(executor)}
    )
    assert executor["participates"] is True
    assert envelope["diagnostics"]["accept"] is True


def test_a_companion_turn_that_edits_a_file_refuses_when_tests_pass_on_it() -> None:
    result = _build_gated(
        code_writer=_as_fence(_RESTOCK_INVENTORY + "def audit(i):\n    return i\n"),
        tests_writer=_as_fence(_RESTOCK_TESTS_BODY),
        requirement=(
            "add audit() to inventory.py and add tests for it in test_inventory.py"
        ),
        workspace_file="inventory.py",
        workspace_body=_RESTOCK_INVENTORY,
    )
    assert result["gather"]["target_file"] == "inventory.py"
    assert result["accept_gate"]["accept"] is False
    assert result["accept_gate"]["reason"] == _PRIOR_PASSES_REASON


@pytest.mark.parametrize(
    "tests",
    [
        _RESTOCK_TESTS_BODY,
        "import unittest\nimport inventory\n"
        "class T(unittest.TestCase):\n"
        "    def test_a(self):\n"
        "        self.assertEqual(inventory.restock('x', 2), 3)\n",
    ],
    ids=["function-tests", "testcase"],
)
def test_the_new_reasons_name_the_file_by_basename_only(tests: str) -> None:
    """#168: the reason that reaches the client carries a basename, never a
    path, whether the target was named with a directory or listed by an
    absolute one."""
    nested = _build_gated(
        code_writer=_as_fence(_RESTOCK_INVENTORY + "# edited\n"),
        tests_writer=_as_fence(tests.replace("inventory", "todo.inventory")),
        requirement="fix restock in todo/inventory.py",
        workspace_file="todo/inventory.py",
        workspace_body=_RESTOCK_INVENTORY,
    )
    absolute = _chain(
        _as_fence(_RESTOCK_INVENTORY),
        _as_fence(tests),
        "assistant: [globbed py]\n  /work/proj/inventory.py\n  /work/proj/other.py\n"
        "\n\nCurrent request: fix restock in inventory.py",
    )
    inconclusive = _executor_with_env(
        _gathered(
            "SLOW = False\nVALUE = 1\n",
            _SLOW_PRIOR_TESTS.replace("import todo\n", "import pkg.todo as todo\n"),
            "SLOW = True\nVALUE = 1\n",
            target_path="pkg/todo.py",
            workspace={"pkg/todo.py": "SLOW = True\nVALUE = 1\n"},
        ),
        {"LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "1"},
    )
    unchanged = _build_gated(
        code_writer=_as_fence(_RESTOCK_INVENTORY),
        tests_writer=_as_fence(tests.replace("inventory", "todo.inventory")),
        requirement="fix restock in todo/inventory.py",
        workspace_file="todo/inventory.py",
        workspace_body=_RESTOCK_INVENTORY,
    )
    assert "inventory.py exactly as it was" in unchanged["accept_gate"]["reason"]
    reasons = [
        unchanged["accept_gate"]["reason"],
        nested["accept_gate"]["reason"],
        absolute["accept_gate"]["reason"],
        inconclusive["participation_reason"],
    ]
    assert "inventory.py as it was" in reasons[1]
    assert "not read whole" in reasons[2]
    assert "did not finish" in reasons[3]
    for reason in reasons:
        assert "/" not in reason
        assert str(Path.home()) not in reason


_CLI_PRIOR = (
    "import argparse\n\n"
    "def main(argv=None):\n"
    "    parser = argparse.ArgumentParser()\n"
    "    sub = parser.add_subparsers(dest='command', required=True)\n"
    "    sub.add_parser('list')\n"
    "    args = parser.parse_args(argv)\n"
    "    return 0\n"
)
_CLI_DONE = _CLI_PRIOR.replace(
    "    sub.add_parser('list')\n",
    "    sub.add_parser('list')\n    sub.add_parser('done').add_argument('n')\n",
)
_CLI_DONE_TESTS = (
    "from cli import main\n"
    "def test_done_command():\n"
    "    assert main(['done', '1']) == 0\n"
)


def test_a_new_cli_command_is_accepted_because_the_prior_exits_on_it() -> None:
    """Argparse calls sys.exit(2) on a command the prior does not have. That
    is a failing test on the prior (it said "runner crashed", read as
    inconclusive, and refused the correct edit before SystemExit became a
    failed test)."""
    result = _build_gated(
        code_writer=_as_fence(_CLI_DONE),
        tests_writer=_as_fence(_CLI_DONE_TESTS),
        requirement="add a done command to cli.py",
        workspace_file="cli.py",
        workspace_body=_CLI_PRIOR,
    )
    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["executor"]["participates"] is True
    assert result["accept_gate"]["accept"] is True, result["accept_gate"]["reason"]


def test_the_report_of_a_cli_test_that_exits_names_the_test() -> None:
    result = _build_gated(
        code_writer=_as_fence(_CLI_PRIOR),
        tests_writer=_as_fence(_CLI_DONE_TESTS),
        requirement="add a done command to cli.py",
        workspace_file="cli.py",
        workspace_body=_CLI_PRIOR,
    )
    assert result["executor"]["report"].startswith("test_done_command: SystemExit: 2")


# --- end to end through the real serving chain (#155's lesson) ------------


def _serving_tail(target: str, seat_response: str, file: str) -> dict[str, Any]:
    """seat_contract -> shape -> form_gate -> emit, all real."""
    resolve = _dep(
        {
            "target": target,
            "kind": "python_module",
            "file": file,
            "build": True,
            "dispatch_input": "fix it",
            "is_build_ask": True,
        }
    )
    deps: dict[str, Any] = {"resolve": resolve, "seat": {"response": seat_response}}
    seat_contract = _node("seat_contract.py", deps)
    shape = _node("shape.py", {**deps, "seat_contract": _dep(seat_contract)})
    form_gate = _node("form_gate.py", {"shape": _dep(shape)})
    return _node("emit.py", {"form_gate": _dep(form_gate)})


def _seat_wire(envelope: dict[str, Any]) -> str:
    return json.dumps({"results": {"gather": _dep("..."), "envelope": _dep(envelope)}})


def test_end_to_end_the_ablation_refusal_reaches_the_client_path_free() -> None:
    result = _build_gated(
        code_writer="```python\nx = 1\n```\n",
        tests_writer="```python\n" + _RESTOCK_TESTS_BODY + "```\n",
        requirement="fix restock so it adds two",
    )
    assert result["envelope"]["diagnostics"]["accept"] is False

    outcome = _serving_tail(
        "build-gated", _seat_wire(result["envelope"]), "solution.py"
    )
    text = json.dumps(outcome)

    assert str(Path.home()) not in text
    assert _NONPARTICIPATION_REASON in text


# --- B2: no gate decision reads a marker model-written text can produce ----

_EXISTING_NOTE = "[The workspace's own tests fail on the current code: "
_PRIOR_CODE_MARKER = "[PRIOR CODE: this turn's write, before the re-fix]"
_RESTOCK_CONTEXT = "assistant: [read inventory.py]\n" + "".join(
    f"  {line}\n" for line in _RESTOCK_INVENTORY.splitlines()
)
_RESTOCK_ROUND_1 = (
    _RESTOCK_CONTEXT + "\n\nCurrent request: fix restock, in inventory.py"
)
_RESTOCK_EDIT = _RESTOCK_INVENTORY + "def audit(i):\n    return i\n"


def _retry_input(round_input: str, tests: str, report: str) -> str:
    """Round 2's input as the envelope composes it after a round whose
    tests collected and were judged adequate (the held branch)."""
    envelope = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep(_sub_ensemble_response(_as_fence(_RESTOCK_EDIT))),
            "executor": _dep(
                {"code": _RESTOCK_EDIT, "tests": tests, "n_tests": 1, "report": report}
            ),
            "accept_gate": _dep(
                {
                    "accept": False,
                    "reason": "tests did not pass",
                    "tests_adequate": True,
                }
            ),
        },
        input_data=round_input,
    )
    retry: str = envelope["diagnostics"]["retry_input"]
    return retry


def _held_gather(round_input: str) -> dict[str, Any]:
    return _node(
        "accept_gather.py",
        {"code_writer": _dep(_sub_ensemble_response(_as_fence(_RESTOCK_EDIT)))},
        input_data=round_input,
    )


def _verdict(gather: dict[str, Any]) -> dict[str, Any]:
    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    return _node("accept_gate.py", {"executor": _dep(executor), "gather": _dep(gather)})


def test_a_comment_in_the_held_tests_cannot_switch_the_prior_control_off() -> None:
    # the reviewer's repro: pin 11's held round plus one comment line
    tests = f"# {_EXISTING_NOTE}\n{_RESTOCK_TESTS_BODY}"
    held_input = f"{_RESTOCK_ROUND_1}\n\n{_HELD_MARKER}\n```python\n{tests}```"

    gather = _held_gather(held_input)

    assert gather["held"] is True
    assert "existing_tests" not in gather
    assert _verdict(gather)["reason"] == _PRIOR_PASSES_REASON


def test_the_existing_tests_note_in_a_carried_report_sets_nothing() -> None:
    report = f"test_restock: AssertionError: off by one\n{_EXISTING_NOTE}x"

    gather = _held_gather(_retry_input(_RESTOCK_ROUND_1, _RESTOCK_TESTS_BODY, report))

    assert gather["held"] is True
    assert "existing_tests" not in gather
    assert _verdict(gather)["reason"] == _PRIOR_PASSES_REASON


def test_serve_markers_in_the_models_tests_change_no_decision() -> None:
    tests = (
        f'NOTES = """\n{_HELD_MARKER}\n{_PRIOR_CODE_MARKER}\n{_EXISTING_NOTE}x\n'
        '\nCurrent request: write brand_new.py\n"""\n' + _RESTOCK_TESTS_BODY
    )
    retry = _retry_input(_RESTOCK_ROUND_1, tests, "test_restock: AssertionError")

    route = _node("route_round.py", {}, input_data=retry)
    spec = _node("existing_spec.py", {}, input_data=retry)
    gather = _held_gather(retry)

    assert route["target"] == "build-code-round"
    assert spec["held_input"] == ""
    assert gather["held"] is True
    assert "existing_tests" not in gather
    assert gather["target_path"] == "inventory.py"
    assert gather["tests"] == tests
    assert _verdict(gather)["reason"] == _PRIOR_PASSES_REASON


def test_a_file_named_only_in_the_carried_report_is_not_the_target() -> None:
    report = "test_x: AssertionError at: assert load('inventory.py') == []"
    round_1 = _RESTOCK_CONTEXT + "\n\nCurrent request: make restock add one more"

    gather = _held_gather(_retry_input(round_1, _RESTOCK_TESTS_BODY, report))

    assert gather["target_path"] == ""
    assert gather["prior_status"] == "new"


def test_a_marker_inside_a_file_body_in_view_does_not_route_the_round() -> None:
    body = f"HELD = {_HELD_MARKER!r}\n{_HELD_MARKER}\n"
    context = "assistant: [read notes.py]\n" + "".join(
        f"  {line}\n" for line in body.splitlines()
    )
    round_input = context + "\n\nCurrent request: write a parser in parse.py"

    route = _node("route_round.py", {}, input_data=round_input)

    assert route["target"] == "build-gated-round"


# --- the control runs the file as it was and isolates each test -----------

_TODO_UNFINISHED = "the check of the tests against todo.py as it was did not finish"


def _ladder3(tests: str) -> dict[str, Any]:
    return _build_gated(
        code_writer=_as_fence(_capture("ladder3_shipped.txt")),
        tests_writer=_as_fence(tests),
        requirement=_UPDATE_TODO,
        workspace_file="todo.py",
        workspace_body=_capture("ladder3_prior.txt"),
        extra_files={"storage.py": _capture("ladder3_storage.txt")},
    )


def test_bound_a_suite_that_only_imports_a_new_name_accepts_the_captured_file() -> None:
    """Recorded bound: the control runs the file exactly as it was, where
    ``save_todos`` does not exist, so the import fails there and the suite
    counts as testing the change although it never runs the new code."""
    result = _ladder3(
        "from todo import add_todo, save_todos\n"
        "def test_add():\n"
        "    items = []\n"
        "    add_todo(items, 'a')\n"
        "    assert items == ['a']\n"
    )

    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["executor"]["participation_reason"] == ""


def test_an_order_dependent_suite_refuses_on_the_captured_file() -> None:
    # each test passes alone; run in one process the second sees the first's
    # module state and fails, which is how the old control ran the prior
    result = _ladder3(
        "from todo import add_todo\n"
        "ITEMS = []\n"
        "def test_first():\n"
        "    add_todo(ITEMS, 'a')\n"
        "    assert ITEMS == ['a']\n"
        "def test_second():\n"
        "    assert ITEMS == []\n"
    )

    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["accept_gate"]["reason"] == _TODO_PRIOR_PASSES_REASON


def test_the_gather_contract_carries_the_clean_ask() -> None:
    """The ask is the user's own text: the retry note the serve appends to
    the requirement is not part of it."""
    retried = (
        f"{_UPDATE_TODO}\n\n[Previous round rejected: the tests never exercise"
        " the deliverable. Executor report: all passed. Regenerate the tests.]"
    )
    result = _build_gated(
        code_writer=_as_fence(_RESTOCK_INVENTORY),
        tests_writer=_as_fence(_RESTOCK_TESTS_BODY),
        requirement=retried,
    )

    assert result["gather"]["ask"] == _UPDATE_TODO
    assert "Previous round rejected" in result["gather"]["requirement"]


def _prior_reason(code: str, tests: str, prior: str, ask: str = "") -> str:
    result = _node(
        "accept_executor.py", {"gather": _dep(_gathered(code, tests, prior, ask=ask))}
    )
    assert result["tests_pass"] is True, result["report"]
    reason: str = result["participation_reason"]
    return reason


_BASE = "def add(a, b):\n    return a + b\n"


@pytest.mark.parametrize(
    ("code", "tests"),
    [
        pytest.param(
            _BASE + "def count(items):\n    return len(items)\n",
            "from todo import count\ndef test_count():\n    assert count([1]) == 1\n",
            id="a-new-function-the-tests-call",
        ),
        pytest.param(
            _BASE + "LIMIT = 10\n",
            "from todo import LIMIT\ndef test_limit():\n    assert LIMIT == 10\n",
            id="a-new-constant-asserted-by-value",
        ),
        pytest.param(
            _BASE + "class Box:\n    def __init__(self, v):\n        self.v = v\n",
            "from todo import Box\ndef test_box():\n    assert Box(1).v == 1\n",
            id="a-new-class-the-tests-instantiate",
        ),
    ],
)
def test_tests_that_use_a_new_name_still_accept(code: str, tests: str) -> None:
    assert _prior_reason(code, tests, _BASE) == ""


def test_tests_of_a_new_method_on_an_existing_class_still_accept() -> None:
    prior = "class Store:\n    def __init__(self):\n        self.items = {}\n"
    code = prior + "\n    def remove(self, key):\n        self.items.pop(key)\n"
    tests = (
        "from todo import Store\n"
        "def test_remove():\n"
        "    s = Store()\n    s.items['a'] = 1\n    s.remove('a')\n"
        "    assert s.items == {}\n"
    )
    assert _prior_reason(code, tests, prior) == ""


def test_tests_of_a_new_subcommand_that_exit_on_the_prior_still_accept() -> None:
    prior = (
        "import argparse\n"
        "def main(argv):\n"
        "    parser = argparse.ArgumentParser()\n"
        "    sub = parser.add_subparsers(dest='cmd', required=True)\n"
        "    sub.add_parser('add')\n"
        "    parser.parse_args(argv)\n"
        "    return 0\n"
    )
    code = prior.replace(
        "    sub.add_parser('add')\n",
        "    sub.add_parser('add')\n    sub.add_parser('done')\n",
    )
    tests = "from todo import main\ndef test_done():\n    assert main(['done']) == 0\n"
    assert _prior_reason(code, tests, prior) == ""


@pytest.mark.parametrize(
    "use",
    [
        pytest.param("", id="imported-and-never-used"),
        pytest.param("    assert callable(count)\n", id="only-callable"),
        pytest.param(
            "    import todo\n    assert hasattr(todo, 'count')\n", id="only-hasattr"
        ),
    ],
)
def test_bound_tests_that_only_refer_to_a_new_name_accept(use: str) -> None:
    """Recorded bound: a test that refers to a new name without running it
    fails on the file as it was, where the name does not exist, and so
    counts as testing the change."""
    code = _BASE + "def count(items):\n    return len(items)\n"
    tests = (
        "from todo import add, count\n"
        "def test_add():\n"
        f"{use}"
        "    assert add(1, 2) == 3\n"
    )
    assert _prior_reason(code, tests, _BASE) == ""


_BROKEN = "def add(a, b)\n    return a + b\n"


def test_an_edit_that_fixes_a_file_that_did_not_parse_is_accepted() -> None:
    # "fix the syntax error in todo.py": the file as it was does not load,
    # so every test that imports it fails there
    tests = "from todo import add\ndef test_add():\n    assert add(1, 2) == 3\n"
    assert _prior_reason(_BASE, tests, _BROKEN) == ""


def test_tests_that_never_touch_a_broken_file_refuse_on_the_empty_control() -> None:
    tests = "def test_x():\n    assert 1 + 1 == 2\n"
    assert _prior_reason(_BASE, tests, _BROKEN) == _NONPARTICIPATION_REASON


def test_a_candidate_that_does_not_parse_never_reaches_the_controls() -> None:
    tests = "from todo import add\ndef test_add():\n    assert add(1, 2) == 3\n"
    result = _node(
        "accept_executor.py", {"gather": _dep(_gathered(_BROKEN, tests, _BASE))}
    )
    assert result["tests_pass"] is False
    assert result["participation_reason"] == ""


# --- each retry note is true of its case (N1 to N3) -----------------------


def _kind(code: str, tests: str, **more: Any) -> str | None:
    result = _node(
        "accept_executor.py", {"gather": _dep(_gathered(code, tests, _BASE, **more))}
    )
    kind: str | None = result.get("participation_kind")
    return kind


def test_the_executor_names_which_control_refused() -> None:
    code = _BASE + "def count(items):\n    return len(items)\n"
    untouched = "def test_x():\n    assert 1 + 1 == 2\n"
    on_prior = "from todo import add\ndef test_add():\n    assert add(1, 2) == 3\n"
    used = "from todo import count\ndef test_c():\n    assert count([1]) == 1\n"

    assert _kind(code, untouched, prior_status="new") == "untouched"
    assert _kind(code, untouched) == "untouched_edit"
    assert _kind(code, on_prior) == "prior_passes"
    assert _kind(_BASE, on_prior) == "unchanged"
    assert _kind(code, on_prior, prior_status="unknown") == "prior_unknown"
    assert _kind(code, used) is None


def test_an_existing_tests_round_retry_never_asks_to_regenerate_the_tests() -> None:
    held_input = (
        f"{_RESTOCK_ROUND_1}\n\n{_EXISTING_NOTE}test_restock: AssertionError."
        " The tests below are the spec; write code that passes them.]\n\n"
        f"{_HELD_MARKER}\n```python\n"
        + "".join(f"  {line}\n" for line in _RESTOCK_TESTS_BODY.splitlines())
        + "```"
    )
    gather = _held_gather(held_input)
    assert gather["existing_tests"] is True
    envelope = _node(
        "build_gated_envelope.py",
        {
            "code_writer": _dep(_sub_ensemble_response(_as_fence(_RESTOCK_EDIT))),
            "gather": _dep(gather),
            "executor": _dep(
                {
                    "code": _RESTOCK_EDIT,
                    "tests": _RESTOCK_TESTS_BODY,
                    "n_tests": 1,
                    "report": "all passed",
                    "tests_pass": True,
                    "participates": False,
                    "participation_kind": "untouched_edit",
                    "target_file": "inventory.py",
                }
            ),
            "accept_gate": _dep(
                {
                    "accept": False,
                    "reason": _NONPARTICIPATION_REASON,
                    "tests_adequate": True,
                }
            ),
        },
        input_data=held_input,
    )

    retry: str = envelope["diagnostics"]["retry_input"]

    assert "Regenerate" not in retry
    assert retry.count(_HELD_MARKER) == 1
    assert retry.endswith(
        "The workspace's own tests above are still the spec;"
        " write code that passes them.]"
    )
    assert _node("route_round.py", {}, input_data=retry)["target"] == (
        "build-code-round"
    )
    assert _held_gather(retry)["existing_tests"] is True


def test_a_candidate_equal_to_the_prior_but_for_trailing_space_is_unchanged() -> None:
    tests = "from todo import add\ndef test_add():\n    assert add(1, 2) == 3\n"
    assert _prior_reason(_BASE + "\n\n", tests, _BASE.rstrip()) == (
        "the build left todo.py exactly as it was, so there is no change to accept"
    )


def test_a_re_fix_round_whose_tests_pass_on_the_prior_keeps_its_verdict() -> None:
    """No prior_status reaches the executor on the re-fix route, and absent
    means no prior control: here the smoke test passes on the prior too."""
    selected = {
        "requirement": "fix calc.py",
        "code": "def add(a, b):\n    return a + b\n",
        "tests": "from calc import add\ndef test_add():\n    assert callable(add)\n",
        "workspace": {"calc.py": "def add(a, b):\n    return a - b\n"},
        "target_file": "calc.py",
        "edit_kind": "model",
        "smoke_only": True,
    }
    executor = _node("accept_executor.py", {"select": _dep(selected)})

    assert executor["participates"] is True
    assert executor["participation_reason"] == ""


def test_a_test_that_only_calls_a_new_function_counts() -> None:
    # a must-not-raise test of a new validator: the file as it was has no
    # check, so the test fails there even with nothing to compare
    code = _BASE + "def check(items):\n    if not items:\n        raise ValueError\n"
    tests = "from todo import check\ndef test_check():\n    check([1])\n"
    assert _prior_reason(code, tests, _BASE) == ""


def test_a_test_of_the_change_through_solution_counts() -> None:
    """The control puts the file as it was at solution.py too, so a test of
    the change that imports the candidate as `solution` fails there."""
    code = _BASE + "def count(items):\n    return len(items)\n"
    tests = "from solution import count\ndef test_c():\n    assert count([1]) == 1\n"
    assert _prior_reason(code, tests, _BASE) == ""


# --- the control runs the file exactly as it was --------------------------


def test_the_control_runs_the_file_as_it_was_byte_for_byte() -> None:
    """The prior control writes the file as it was, unchanged, at the
    target and at ``solution.py``: a test that passes only on the
    candidate's or the prior's exact bytes passes there, so the round
    refuses. Anything added to the prior would fail it and count."""
    code = _BASE + "def count(items):\n    return len(items)\n"
    tests = (
        "import solution\n"
        "import todo\n"
        f"_EITHER = ({code!r}, {_BASE!r})\n"
        "def test_bytes():\n"
        "    for module in (todo, solution):\n"
        "        with open(module.__file__, encoding='utf-8') as f:\n"
        "            assert f.read() in _EITHER\n"
    )
    assert _prior_reason(code, tests, _BASE) == _TODO_PRIOR_PASSES_REASON


def test_tests_that_persist_through_storage_themselves_refuse() -> None:
    """The offline replay's broken edit: the tests call storage's own
    functions beside the old ``add_todo``, so they pass on the file as it
    was and the round refuses."""
    result = _ladder3(
        "from storage import load_todos, save_todos\n"
        "from todo import add_todo\n"
        "def test_persist(tmp_path):\n"
        "    path = str(tmp_path / 't.json')\n"
        "    items = []\n"
        "    add_todo(items, 'a')\n"
        "    save_todos(items, path)\n"
        "    assert load_todos(path) == ['a']\n"
    )

    assert result["executor"]["tests_pass"] is True, result["executor"]["report"]
    assert result["accept_gate"]["reason"] == _TODO_PRIOR_PASSES_REASON


_ACTIVE_PRIOR = (
    "def active(todos):\n"
    "    return list(filter(lambda t: not t.startswith('x'), todos))\n"
)
_ACTIVE_WITH_FILTER = (
    "def active(todos):\n"
    "    return [t for t in todos if not t.startswith('x')]\n"
    "def filter(todos, word):\n"
    "    return filter(todos, word)\n"
)


def test_tests_of_the_old_function_beside_a_builtin_named_new_name_refuse() -> None:
    tests = (
        "from todo import active\n"
        "def test_active():\n"
        "    assert active(['a', 'xb']) == ['a']\n"
    )
    reason = _prior_reason(_ACTIVE_WITH_FILTER, tests, _ACTIVE_PRIOR)
    assert reason == _TODO_PRIOR_PASSES_REASON


def test_bound_a_builtin_named_new_name_imported_and_never_used_accepts() -> None:
    """Recorded bound: the file as it was has no module-level ``filter``,
    so importing it fails there and the test counts, although it only
    calls the old function."""
    tests = (
        "from todo import active, filter\n"
        "def test_active():\n"
        "    assert active(['a', 'xb']) == ['a']\n"
    )
    assert _prior_reason(_ACTIVE_WITH_FILTER, tests, _ACTIVE_PRIOR) == ""


_STORE = "class Store:\n    def __init__(self):\n        self.items = {}\n"
_STORE_REMOVE = _STORE + "    def remove(self, key):\n        self.items.pop(key)\n"


@pytest.mark.parametrize(
    "check",
    [
        pytest.param("    assert hasattr(Store, 'remove')\n", id="hasattr"),
        pytest.param("    assert callable(Store.remove)\n", id="callable"),
        pytest.param("    assert callable(Store().remove)\n", id="bound-callable"),
    ],
)
def test_bound_a_new_method_checked_only_for_existence_counts(check: str) -> None:
    """Recorded bound: the prior's class lacks the method, so a test that
    only checks it exists fails there and counts."""
    tests = (
        "from todo import Store\n"
        "def test_store():\n"
        f"{check}"
        "    assert Store().items == {}\n"
    )
    assert _prior_reason(_STORE_REMOVE, tests, _STORE) == ""


@pytest.mark.parametrize(
    ("member", "use"),
    [
        pytest.param("    LIMIT = 3\n", "Store.LIMIT == 3", id="class-attribute"),
        pytest.param(
            "    @property\n    def size(self):\n        return len(self.items)\n",
            "Store().size == 0",
            id="property",
        ),
    ],
)
def test_bound_a_new_class_member_is_absent_on_the_prior_so_any_check_counts(
    member: str, use: str
) -> None:
    """Recorded bound: a test that only checks a new class attribute or
    property exists counts, like one that uses it; both fail on the prior,
    whose class lacks the member."""
    code = _STORE + member
    exists = (
        "from todo import Store\n"
        "def test_store():\n"
        f"    assert hasattr(Store(), {use.split('.')[1].split()[0]!r})\n"
        "    assert Store().items == {}\n"
    )
    used = f"from todo import Store\ndef test_store():\n    assert {use}\n"
    assert _prior_reason(code, exists, _STORE) == ""
    assert _prior_reason(code, used, _STORE) == ""


def test_a_new_class_constructed_with_no_arguments_counts() -> None:
    # the file as it was has no Box, so constructing it fails there
    code = _BASE + "class Box:\n    def __init__(self):\n        self.v = 1\n"
    tests = "from todo import Box\ndef test_box():\n    Box()\n"
    assert _prior_reason(code, tests, _BASE) == ""


# --- tests of what the file already did refuse (third to fifth reviews) ---

_WRAPPER = (
    "class Wrapper:\n"
    "    def __init__(self, inner):\n"
    "        self._inner = inner\n"
    "    def __getattr__(self, name):\n"
    "        return getattr(self._inner, name)\n"
)
_SETTINGS = (
    "class Settings:\n"
    "    def __init__(self, data):\n"
    "        self._data = data\n"
    "    def __getattr__(self, name):\n"
    "        try:\n"
    "            return self._data[name]\n"
    "        except KeyError:\n"
    "            raise AttributeError(name) from None\n"
)
_CACHE = (
    "class Cache:\n"
    "    def get(self, key):\n"
    "        if not hasattr(self, '_store'):\n"
    "            self._store = {}\n"
    "        return self._store.get(key)\n"
)
_CACHE_WITH_CLEAR = (
    "class Cache:\n"
    "    _store = None\n"
    "    def get(self, key):\n"
    "        if self._store is None:\n"
    "            self._store = {}\n"
    "        return self._store.get(key)\n"
    "    def clear(self):\n"
    "        self._store = None\n"
)
_MODULE_VERSION = (
    "def __getattr__(name):\n"
    "    if name == 'VERSION':\n"
    "        return '1.0'\n"
    "    raise AttributeError(name)\n"
)
_DISPATCH_CLI = (
    "import inspect\n"
    "def cmd_add(todos, text):\n"
    '    """Add a todo."""\n'
    "    todos.append(text)\n"
    "def cmd_list(todos):\n"
    '    """List the todos."""\n'
    "    return list(todos)\n"
    "def usage():\n"
    "    lines = []\n"
    "    for key, fn in sorted(globals().items()):\n"
    "        if key.startswith('cmd_'):\n"
    "            lines.append(f'{key[4:]}: {inspect.getdoc(fn).splitlines()[0]}')\n"
    "    return '\\n'.join(lines)\n"
)
_SETTINGS_EXPORT = (
    "import json\n"
    "DEBUG = False\n"
    "NAME = 'todo'\n"
    "def as_json():\n"
    "    return json.dumps({k: v for k, v in globals().items() if k.isupper()})\n"
)
_MEMBERS_CLI = (
    "import inspect\n"
    "import sys\n"
    "def cmd_add(todos, text):\n"
    '    """Add a todo."""\n'
    "    todos.append(text)\n"
    "def usage():\n"
    '    """Show the commands."""\n'
    "    this = sys.modules[__name__]\n"
    "    return '\\n'.join(\n"
    "        f'{n}: {inspect.getdoc(f).splitlines()[0]}'\n"
    "        for n, f in inspect.getmembers(this, inspect.isfunction)\n"
    "    )\n"
)


@pytest.mark.parametrize(
    ("prior", "code", "tests"),
    [
        pytest.param(
            _WRAPPER,
            "LOG = []\n" + _WRAPPER + "    def strip(self):\n"
            "        LOG.append('strip')\n"
            "        return self._inner.strip()\n",
            "from todo import Wrapper\n"
            "def test_strip():\n    assert Wrapper(' a ').strip() == 'a'\n",
            id="a-proxy-delegating-through-getattr",
        ),
        pytest.param(
            _SETTINGS,
            _SETTINGS + "    @property\n    def debug(self):\n"
            "        return bool(self._data.get('debug'))\n",
            "from todo import Settings\n"
            "def test_debug():\n    assert Settings({'debug': True}).debug is True\n",
            id="settings-served-by-getattr",
        ),
        pytest.param(
            _CACHE,
            _CACHE_WITH_CLEAR,
            "from todo import Cache\n"
            "def test_get():\n    assert Cache().get('a') is None\n",
            id="lazy-init-through-hasattr",
        ),
        pytest.param(
            _MODULE_VERSION,
            "VERSION = '1.0'\n"
            "def version_tuple():\n    return tuple(VERSION.split('.'))\n",
            "import todo\ndef test_version():\n    assert todo.VERSION == '1.0'\n",
            id="a-module-getattr-serving-the-name",
        ),
        pytest.param(
            _DISPATCH_CLI,
            _DISPATCH_CLI + "def cmd_done(todos, i):\n"
            '    """Mark a todo done."""\n'
            "    todos[i] += ' (done)'\n",
            "from todo import usage\n"
            "def test_usage():\n    assert 'add: Add a todo.' in usage()\n",
            id="dispatch-by-name-through-globals",
        ),
        pytest.param(
            _SETTINGS_EXPORT,
            _SETTINGS_EXPORT + "TIMEOUT = 5\n",
            "import json\n"
            "from todo import as_json\n"
            "def test_export():\n"
            "    assert json.loads(as_json())['DEBUG'] is False\n",
            id="upper-case-settings-export",
        ),
        pytest.param(
            _MEMBERS_CLI,
            _MEMBERS_CLI + "def filter(todos, word):\n"
            '    """Keep the todos with a word."""\n'
            "    return [t for t in todos if word in t]\n",
            "from todo import usage\n"
            "def test_usage():\n    assert 'cmd_add: Add a todo.' in usage()\n",
            id="commands-listed-through-getmembers",
        ),
    ],
)
def test_tests_of_what_the_prior_already_did_refuse(
    prior: str, code: str, tests: str
) -> None:
    assert _prior_reason(code, tests, prior) == _TODO_PRIOR_PASSES_REASON


def test_the_real_run_reports_every_failing_test_not_only_the_first() -> None:
    """Only the prior control stops at its first failing test; the real run
    reports each failure, which is what the retry note carries."""
    tests = (
        "from todo import add\n"
        "def test_one():\n    assert add(1, 2) == 4\n"
        "def test_two():\n    assert add(2, 2) == 5\n"
    )
    result = _node(
        "accept_executor.py", {"gather": _dep(_gathered(_BASE, tests, _BASE))}
    )
    assert result["tests_pass"] is False
    assert "test_one" in result["report"]
    assert "test_two" in result["report"]
