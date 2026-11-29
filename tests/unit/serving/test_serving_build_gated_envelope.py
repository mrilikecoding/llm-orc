"""Unit tests for the build-gated ``envelope`` node (WP-D8).

The build-gated shape's terminal: it carries the code deliverable (artifacts[0])
plus the accept-gate verdict (accept / reason / signals) in the ADR-024
diagnostics, so the serving marshal consumes a faithful structured artifact and
the client sees the accept/another-round decision (ODP-2). The surviving ADR-024
container shape is preserved; the retired calibration subfields stay absent.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
ENVELOPE = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "build_gated_envelope.py"


def _sub_ensemble_response(terminal_text: str) -> str:
    node = {"response": terminal_text, "status": "success"}
    return json.dumps(
        {
            "ensemble": "code-generator",
            "status": "completed",
            "results": {"synthesizer": node},
        }
    )


def _envelope(
    code_terminal: str,
    gate_verdict: dict[str, Any],
    executor_code: str | None = None,
) -> dict[str, Any]:
    deps: dict[str, Any] = {
        "code_writer": {"response": _sub_ensemble_response(code_terminal)},
        "accept_gate": {"response": json.dumps(gate_verdict)},
    }
    if executor_code is not None:
        deps["executor"] = {"response": json.dumps({"code": executor_code})}
    payload = json.dumps({"dependencies": deps})
    out = subprocess.run(
        [sys.executable, str(ENVELOPE)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_envelope_carries_code_and_accept_verdict() -> None:
    env = _envelope(
        "def f():\n    return 1",
        {"accept": True, "tests_pass": True, "tests_adequate": True, "reason": "ok"},
        executor_code="def f():\n    return 1",
    )
    assert env["status"] == "success"
    assert env["artifacts"][0]["content"] == "def f():\n    return 1"
    assert env["primary"] == "def f():\n    return 1"
    diag = env["diagnostics"]
    assert diag["accept"] is True
    assert diag["tests_pass"] is True
    assert diag["tests_adequate"] is True


def test_envelope_survives_a_crashed_code_writer_terminal() -> None:
    """SF3: envelope runs via on_dependency_failure: run precisely when
    code_writer crashed — its own child ensemble's terminal node then
    has response: None (present, not absent). _helpers.terminal used to
    return None for that shape, and extract_code(None) raised
    TypeError, crashing this round's own refusal composer instead of
    letting it compose an honest empty-code reject."""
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
            "dependencies": {
                "code_writer": {"response": crashed_sub_ensemble},
                "accept_gate": {
                    "response": json.dumps(
                        {"accept": False, "reason": "no code produced"}
                    )
                },
            }
        }
    )
    out = subprocess.run(
        [sys.executable, str(ENVELOPE)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)

    assert result["artifacts"][0]["content"] == ""
    assert result["diagnostics"]["accept"] is False


def test_envelope_carries_reject_verdict_and_reason() -> None:
    env = _envelope(
        "def f():\n    return 1",
        {
            "accept": False,
            "tests_pass": True,
            "tests_adequate": False,
            "reason": "tests inadequate to verify the requirement",
        },
    )
    diag = env["diagnostics"]
    assert diag["accept"] is False
    assert "inadequate" in diag["accept_reason"]


def test_envelope_extracts_code_from_fenced_seat_output() -> None:
    """Fallback extraction: only a rejected round lacks executed code."""
    env = _envelope(
        "Here it is:\n```python\nx = 1\n```",
        {"accept": False, "reason": "no"},
    )
    assert env["artifacts"][0]["content"] == "x = 1"


def test_envelope_drops_a_seat_emitted_test_fence_from_the_deliverable() -> None:
    """The shipped artifact must be the code, not code + an embedded copy of
    the tests (two-fence seat output; live finding 2026-07-09)."""
    env = _envelope(
        "Code:\n```python\nx = 1\n```\nTests:\n"
        "```python\ndef test_x():\n    assert x == 1\n```",
        {"accept": False, "reason": "no"},
    )
    assert env["artifacts"][0]["content"] == "x = 1"


def test_envelope_preserves_adr024_container_without_retired_subfields() -> None:
    env = _envelope("x = 1", {"accept": True, "reason": "ok"})
    for field in ("primary", "structured", "artifacts", "diagnostics"):
        assert field in env
    assert "calibration_verdict" not in env["diagnostics"]
    assert "audit_findings" not in env["diagnostics"]


def _envelope_with_input(
    code_terminal: str,
    gate_verdict: dict[str, Any],
    base_input: str,
    executor_report: str = "",
    executor_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    executor_result: dict[str, Any] = {
        "tests_pass": False,
        "report": executor_report,
    }
    executor_result.update(executor_extra or {})
    payload = json.dumps(
        {
            "input_data": base_input,
            "dependencies": {
                "code_writer": {"response": _sub_ensemble_response(code_terminal)},
                "accept_gate": {"response": json.dumps(gate_verdict)},
                "executor": {"response": json.dumps(executor_result)},
            },
        }
    )
    out = subprocess.run(
        [sys.executable, str(ENVELOPE)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def test_reject_envelope_composes_a_retry_input_for_the_next_round() -> None:
    """The bounded retry round (issue #89, ADR-048 §5): the loop primitive's
    carry REPLACES the next iteration's input, so a rejected round's envelope
    composes diagnostics.retry_input = the original turn plus the failure
    report — the next round regenerates with the evidence in hand."""
    env = _envelope_with_input(
        "def f():\n    return 1",
        {"accept": False, "tests_pass": False, "reason": "tests did not pass"},
        base_input="Write f() in f.py",
        executor_report="test_f: AssertionError()",
    )
    retry = env["diagnostics"]["retry_input"]
    assert "Write f() in f.py" in retry
    assert "test_f: AssertionError()" in retry


def test_reject_with_ran_adequate_tests_carries_them_held_in_retry_input() -> None:
    """The TDD retry loop (issue #100): when the round's tests collected and
    ran (n_tests > 0) and the judge passed them, the reject carry embeds the
    tests under the HELD TESTS sentinel — round 2 holds them as the spec and
    regenerates only the code."""
    env = _envelope_with_input(
        "def f():\n    return 2",
        {
            "accept": False,
            "tests_pass": False,
            "tests_adequate": True,
            "reason": "tests did not pass",
        },
        base_input="Write f() in f.py",
        executor_report="test_f: AssertionError()",
        executor_extra={"n_tests": 2, "tests": "def test_f():\n    assert f() == 1"},
    )
    retry = env["diagnostics"]["retry_input"]
    assert "Write f() in f.py" in retry
    assert "[HELD TESTS" in retry
    # embedded two spaces in, so no line of the model's tests is column 0
    assert "  def test_f():\n      assert f() == 1" in retry


def test_reject_with_uncollected_tests_regenerates_fresh() -> None:
    """Tests that never collected (n_tests == 0) are not a spec — the carry
    stays the fresh-regeneration form."""
    env = _envelope_with_input(
        "def f():\n    return 2",
        {
            "accept": False,
            "tests_pass": False,
            "tests_adequate": True,
            "reason": "tests did not pass",
        },
        base_input="Write f() in f.py",
        executor_report="no test_* functions or TestCase classes found",
        executor_extra={"n_tests": 0, "tests": "garbage"},
    )
    retry = env["diagnostics"]["retry_input"]
    assert "[HELD TESTS" not in retry
    assert "Write f() in f.py" in retry


def test_reject_with_inadequate_tests_regenerates_fresh() -> None:
    """Judge-rejected tests are not a spec worth holding."""
    env = _envelope_with_input(
        "def f():\n    return 2",
        {
            "accept": False,
            "tests_pass": True,
            "tests_adequate": False,
            "reason": "tests inadequate to verify the requirement",
        },
        base_input="Write f() in f.py",
        executor_extra={"n_tests": 2, "tests": "def test_f():\n    assert True"},
    )
    assert "[HELD TESTS" not in env["diagnostics"]["retry_input"]


@pytest.mark.parametrize(
    "reason",
    [
        "the tests pass on todo.py as it was before this change, "
        "so they do not test the change",
    ],
)
def test_a_participation_refusal_regenerates_the_tests_not_only_the_code(
    reason: str,
) -> None:
    """#84: tests that passed on the file as it was (or with the file
    empty) are not a spec worth holding; holding them is how the round-2
    retry refused the same tests twice. The carry names the fix, and has no
    HELD marker, so the loop's router picks the fresh round again."""
    env = _envelope_with_input(
        "def f():\n    return 2",
        {
            "accept": False,
            "tests_pass": True,
            "tests_adequate": True,
            "reason": reason,
        },
        base_input="update todo.py to keep ids",
        executor_report="all passed",
        executor_extra={
            "tests_pass": True,
            "participates": False,
            "participation_reason": reason,
            "participation_kind": "prior_passes",
            "target_file": "todo.py",
            "n_tests": 2,
            "tests": "def test_f():\n    assert f() == 1",
        },
    )
    assert env["diagnostics"]["retry_input"] == (
        "update todo.py to keep ids\n\n"
        f"[Previous round rejected: {reason}. Executor report: all passed."
        " Regenerate the tests: they pass on todo.py as it was. Write tests"
        " that call what the request adds or changes in todo.py and check"
        " what it returns or does.]"
    )


def test_an_unchanged_candidate_tells_both_seats_nothing_changed() -> None:
    reason = "the build left todo.py exactly as it was, so there is no change to accept"
    env = _envelope_with_input(
        "def f():\n    return 2",
        {
            "accept": False,
            "tests_pass": True,
            "tests_adequate": True,
            "reason": reason,
        },
        base_input="update todo.py to keep ids",
        executor_report="all passed",
        executor_extra={
            "tests_pass": True,
            "participates": False,
            "candidate_unchanged": True,
            "target_file": "todo.py",
            "n_tests": 2,
            "tests": "def test_f():\n    assert f() == 1",
        },
    )
    assert env["diagnostics"]["retry_input"] == (
        "update todo.py to keep ids\n\n"
        f"[Previous round rejected: {reason}. Executor report: all passed."
        " The previous round left todo.py unchanged. Write code that changes"
        " todo.py as requested, and tests that fail on todo.py as it was and"
        " pass only once the change is made.]"
    )


def test_a_participating_round_with_adequate_tests_still_holds_them() -> None:
    env = _envelope_with_input(
        "def f():\n    return 2",
        {
            "accept": False,
            "tests_pass": False,
            "tests_adequate": True,
            "reason": "tests did not pass",
        },
        base_input="Write f() in f.py",
        executor_extra={
            "participates": True,
            "n_tests": 2,
            "tests": "def test_f():\n    assert f() == 1",
        },
    )
    assert "[HELD TESTS" in env["diagnostics"]["retry_input"]


def test_envelope_marks_a_held_round_in_diagnostics() -> None:
    """Observability for the TDD retry loop: the round's mode is only
    knowable live from the envelope, so a held round (gather dep carries
    held=true) stamps diagnostics.held_round."""
    payload = json.dumps(
        {
            "input_data": "Write f() in f.py",
            "dependencies": {
                "code_writer": {"response": _sub_ensemble_response("x = 1")},
                "accept_gate": {"response": json.dumps({"accept": True})},
                "gather": {"response": json.dumps({"held": True})},
            },
        }
    )
    out = subprocess.run(
        [sys.executable, str(ENVELOPE)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    env = json.loads(out)
    assert env["diagnostics"]["held_round"] is True


def test_envelope_marks_a_fresh_round_without_gather_held() -> None:
    env = _envelope("x = 1", {"accept": True, "reason": "ok"})
    assert env["diagnostics"]["held_round"] is False


def test_accept_envelope_has_no_retry_input() -> None:
    env = _envelope_with_input(
        "def f():\n    return 1",
        {"accept": True, "tests_pass": True, "tests_adequate": True, "reason": "ok"},
        base_input="Write f() in f.py",
        executor_extra={"code": "def f():\n    return 1"},
    )
    assert env["diagnostics"]["accept"] is True
    assert "retry_input" not in env["diagnostics"]


# --- the tests companion (#123) ---------------------------------------------

_GOOD_VERDICT = {"accept": True, "tests_pass": True, "tests_adequate": True}


def _with_companion(
    companion: dict[str, Any] | None, verdict: dict[str, Any] = _GOOD_VERDICT
) -> dict[str, Any]:
    deps: dict[str, Any] = {
        "code_writer": {"response": _sub_ensemble_response("def f():\n    return 1")},
        "accept_gate": {"response": json.dumps(verdict)},
        "executor": {"response": json.dumps({"code": "def f():\n    return 1"})},
    }
    if companion is not None:
        deps["companion"] = {"response": json.dumps(companion)}
    out = subprocess.run(
        [sys.executable, str(ENVELOPE)],
        input=json.dumps({"dependencies": deps}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


_COMPANION = {
    "companion": True,
    "tests_file": "tests/test_f.py",
    "content": "def test_f():\n    assert 1\n",
    "refused": "",
}


def test_an_accepted_companion_adds_a_tests_artifact_with_content_only() -> None:
    env = _with_companion(_COMPANION)

    assert len(env["artifacts"]) == 2
    tests = env["artifacts"][1]
    assert tests["role"] == "tests"
    assert tests["content"] == _COMPANION["content"]
    assert "path" not in tests
    assert env["diagnostics"]["companion_tests_file"] == "tests/test_f.py"


def test_a_companion_refusal_adds_no_artifact_and_names_the_reason() -> None:
    env = _with_companion({**_COMPANION, "content": "", "refused": "X collides"})

    assert len(env["artifacts"]) == 1
    assert env["diagnostics"]["accept"] is True
    assert env["diagnostics"]["companion_refused"] == "X collides"


def test_a_rejected_round_adds_no_companion_artifact() -> None:
    env = _with_companion(_COMPANION, {"accept": False, "reason": "tests failed"})

    assert len(env["artifacts"]) == 1
    assert "companion_refused" not in env["diagnostics"]


def test_a_missing_or_non_companion_node_leaves_the_envelope_as_before() -> None:
    plain = _with_companion(None)
    other = _with_companion({"companion": False, "content": "", "refused": ""})

    assert len(plain["artifacts"]) == 1
    assert plain == other
    assert "companion_tests_file" not in plain["diagnostics"]


def _participation_retry(kind: str, reason: str) -> str:
    env = _envelope_with_input(
        "def f():\n    return 2",
        {"accept": False, "tests_pass": True, "tests_adequate": True, "reason": reason},
        base_input="write helpers.py with f",
        executor_report="all passed",
        executor_extra={
            "tests_pass": True,
            "participates": False,
            "participation_reason": reason,
            "participation_kind": kind,
            "target_file": "helpers.py",
            "n_tests": 1,
            "tests": "def test_f():\n    assert 1 == 1",
        },
    )
    retry: str = env["diagnostics"]["retry_input"]
    return retry


def test_a_new_files_untouched_tests_note_never_speaks_of_the_file_as_it_was() -> None:
    retry = _participation_retry(
        "untouched", "the tests never exercise the deliverable"
    )
    assert retry.endswith(
        " Regenerate the tests: they never use helpers.py; write tests that use"
        " it and pass only once it does what was asked.]"
    )
    assert "as it was" not in retry
    assert "[HELD TESTS" not in retry


def test_an_edits_untouched_tests_note_says_they_never_touch_the_file() -> None:
    retry = _participation_retry(
        "untouched_edit", "the tests never exercise the deliverable"
    )
    assert retry.endswith(
        " Regenerate the tests: they never use helpers.py; write tests that use"
        " it, fail on helpers.py as it was and pass only once the requested"
        " change is made.]"
    )


@pytest.mark.parametrize("kind", ["prior_unknown", "prior_unplaced", "budget"])
def test_a_refusal_no_test_can_cure_asks_for_no_new_tests(kind: str) -> None:
    """N-4: the file not read whole, a place that cannot be told, or a spent
    budget: new tests change none of these, so the note asks for nothing."""
    retry = _participation_retry(kind, "some reason")
    assert retry.endswith(
        "[Previous round rejected: some reason. Executor report: all passed.]"
    )


def test_an_unfinished_check_asks_for_new_tests_and_says_nothing_of_the_file() -> None:
    retry = _participation_retry("prior_unfinished", "some reason")
    assert retry.endswith("Executor report: all passed. Regenerate the tests.]")
    assert "as it was" not in retry
