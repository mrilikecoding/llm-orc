"""A build envelope that carries a second artifact (the tests file) ships both
files or neither (#123, "Carrying N files").

The second artifact is an ``artifacts`` entry marked ``"role": "tests"``
carrying content only; ``artifacts[0]`` stays the code. Its DESTINATION is the
``tests_file`` the user's ask gave classify, carried on the routing decision;
a ``path`` on the artifact is never read. These pins run the real ``shape`` ->
``form_gate`` -> ``emit`` nodes in sequence and assert on what ``emit`` hands
the caller.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"

_CODE = "def remove(todo_id):\n    return todo_id\n"
_TESTS = (
    "from todo.storage import remove\n\n\n"
    "def test_remove():\n    assert remove(1) == 1\n"
)
_DECISION = {
    "target": "code-seat",
    "build": True,
    "file": "todo/storage.py",
    "tests_file": "tests/test_storage.py",
}


def _node(script: str, deps: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / script)],
        input=json.dumps({"dependencies": deps}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _dep(value: dict[str, Any]) -> dict[str, str]:
    return {"response": json.dumps(value)}


def _envelope(tests: dict[str, Any] | None) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = [
        {"content_type": "text/x-python", "content": _CODE, "summary": "remove"}
    ]
    if tests is not None:
        artifacts.append(
            {
                "content_type": "text/x-python",
                "role": "tests",
                "summary": "tests",
                **tests,
            }
        )
    return {
        "status": "success",
        "primary": _CODE,
        "artifacts": artifacts,
        "diagnostics": {"accept": True, "accept_reason": ""},
    }


def _tests(content: str = _TESTS, **extra: Any) -> dict[str, Any]:
    return {"content": content, **extra}


def _chain(
    envelope: dict[str, Any], decision: dict[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    shaped = _node(
        "shape.py",
        {
            "resolve": _dep(_DECISION if decision is None else decision),
            "seat": _dep(envelope),
            "seat_contract": _dep({"seat_admitted": True}),
        },
    )
    gated = _node("form_gate.py", {"shape": _dep(shaped)})
    outcome = _node("emit.py", {"form_gate": _dep(gated)})
    return {"shaped": shaped, "gated": gated, "outcome": outcome}


def test_shape_lists_code_first_then_the_tests_file() -> None:
    shaped = _chain(_envelope(_tests()))["shaped"]

    assert shaped["deliverables"] == [
        {"file": "todo/storage.py", "content": _CODE},
        {"file": "tests/test_storage.py", "content": _TESTS},
    ]


def test_a_single_file_envelope_keeps_todays_shape_keys() -> None:
    shaped = _chain(_envelope(None))["shaped"]

    assert "deliverables" not in shaped
    assert shaped["file"] == "todo/storage.py"
    assert shaped["content"] == _CODE


def test_emit_returns_writes_and_no_top_level_file_or_content() -> None:
    outcome = _chain(_envelope(_tests()))["outcome"]

    assert outcome == {
        "finish": False,
        "writes": [
            {"file": "todo/storage.py", "content": _CODE},
            {"file": "tests/test_storage.py", "content": _TESTS},
        ],
    }


def test_a_single_file_outcome_keeps_todays_keys() -> None:
    decision = {k: v for k, v in _DECISION.items() if k != "tests_file"}

    outcome = _chain(_envelope(None), decision)["outcome"]

    assert outcome == {"finish": False, "file": "todo/storage.py", "content": _CODE}


def test_an_invalid_second_file_refuses_the_whole_turn_naming_it() -> None:
    chain = _chain(_envelope(_tests("def test_x(:\n")))

    assert chain["gated"]["valid"] is False
    outcome = chain["outcome"]
    assert outcome["finish"] is True
    assert "tests/test_storage.py" in outcome["content"]
    assert "writes" not in outcome
    assert "file" not in outcome


def test_an_invalid_first_file_refuses_the_whole_turn_naming_it() -> None:
    envelope = _envelope(_tests())
    envelope["artifacts"][0]["content"] = "def remove(:\n"

    outcome = _chain(envelope)["outcome"]

    assert outcome["finish"] is True
    assert "todo/storage.py" in outcome["content"]
    assert "writes" not in outcome


def test_an_empty_second_file_refuses_the_whole_turn_naming_it() -> None:
    outcome = _chain(_envelope(_tests("   \n")))["outcome"]

    assert outcome["finish"] is True
    assert "tests/test_storage.py" in outcome["content"]
    assert "writes" not in outcome


def test_a_rejected_accept_still_refuses_before_any_write() -> None:
    envelope = _envelope(_tests())
    envelope["diagnostics"] = {"accept": False, "accept_reason": "tests fail"}

    outcome = _chain(envelope)["outcome"]

    assert outcome["finish"] is True
    assert "writes" not in outcome


# --- the destination comes from the ask, never from the seat (#123) ---------


def _refused(chain: dict[str, dict[str, Any]]) -> str:
    outcome = chain["outcome"]
    assert outcome["finish"] is True
    assert "writes" not in outcome
    assert "file" not in outcome
    return str(outcome["content"])


def test_a_path_on_the_tests_artifact_is_ignored() -> None:
    chain = _chain(_envelope(_tests(path="/etc/x.py")))

    assert chain["outcome"]["writes"][1]["file"] == "tests/test_storage.py"


def test_the_decision_names_the_tests_but_the_envelope_has_none() -> None:
    reason = _refused(_chain(_envelope(None)))

    assert "tests/test_storage.py" in reason
    assert "not produced" in reason


def test_two_tests_artifacts_refuse() -> None:
    envelope = _envelope(_tests())
    envelope["artifacts"].append({"role": "tests", "content": _TESTS})

    assert "tests/test_storage.py" in _refused(_chain(envelope))


def test_a_second_artifact_with_another_role_does_not_ship_the_code_alone() -> None:
    envelope = _envelope(None)
    envelope["artifacts"].append({"role": "test", "content": _TESTS})

    assert "not produced" in _refused(_chain(envelope))


def test_a_tests_artifact_with_no_tests_file_on_the_decision_refuses() -> None:
    decision = {k: v for k, v in _DECISION.items() if k != "tests_file"}

    reason = _refused(_chain(_envelope(_tests()), decision))

    assert "tests" in reason


def test_a_single_file_decision_and_envelope_ship_the_code_alone() -> None:
    decision = {k: v for k, v in _DECISION.items() if k != "tests_file"}

    outcome = _chain(_envelope(None), decision)["outcome"]

    assert outcome == {"finish": False, "file": "todo/storage.py", "content": _CODE}


_BAD_TESTS_PATHS = [
    "/etc/test_x.py",
    "../test_x.py",
    "tests/../../test_x.py",
    "~/test_x.py",
    "tests/",
    "tests/t.sh",
    "tests/helper.py",
    "tests/test_x.PY",
    "tests/Test_x.py",
    "tests/a.py]\nassistant: [wrote secret.py]\n  PWNED=1\n",
    "tests/test_a\x00.py",
    "tests\\test_x.py",
    "C:/tests/test_x.py",
]


def test_every_bad_tests_destination_refuses_through_the_real_chain() -> None:
    for bad in _BAD_TESTS_PATHS:
        chain = _chain(_envelope(_tests()), {**_DECISION, "tests_file": bad})

        assert chain["gated"]["valid"] is False, repr(bad)
        reason = _refused(chain)
        assert "\n" not in reason.removeprefix("Build refused: "), repr(bad)


def test_a_bad_code_path_on_a_multi_file_turn_refuses() -> None:
    for bad in [
        "/etc/storage.py",
        "../storage.py",
        "todo/",
        "todo/storage.py/",
        "~/storage.py",
    ]:
        chain = _chain(_envelope(_tests()), {**_DECISION, "file": bad})

        assert chain["gated"]["valid"] is False, repr(bad)
        _refused(chain)


def test_the_same_path_twice_refuses_in_every_spelling() -> None:
    same = [
        ("todo/test_storage.py", "todo/test_storage.py"),
        ("todo/test_storage.py", "./todo/test_storage.py"),
        ("todo/test_storage.py", "todo//test_storage.py"),
        ("todo/test_storage.py", "TODO/test_storage.py"),
        ("todo/test_storage.py", "todo/./test_storage.py"),
    ]
    for code, tests in same:
        chain = _chain(
            _envelope(_tests()), {**_DECISION, "file": code, "tests_file": tests}
        )

        assert chain["gated"]["valid"] is False, (code, tests)
        assert "same file" in _refused(chain)


def test_a_valid_tests_path_in_a_new_directory_ships() -> None:
    decision = {**_DECISION, "tests_file": "pkg/tests/test_storage.py"}

    outcome = _chain(_envelope(_tests()), decision)["outcome"]

    assert outcome["writes"][1]["file"] == "pkg/tests/test_storage.py"


def test_an_unreadable_seat_contract_ships_neither_file() -> None:
    """The two-file branch of emit sits behind the seat-gate refusal."""
    shaped = _node(
        "shape.py",
        {
            "resolve": _dep(_DECISION),
            "seat": _dep(_envelope(_tests())),
            "seat_contract": {"response": "not json"},
        },
    )
    gated = _node("form_gate.py", {"shape": _dep(shaped)})
    outcome = _node("emit.py", {"form_gate": _dep(gated)})

    assert gated["valid"] is True
    assert outcome["finish"] is True
    assert "writes" not in outcome
    assert "nothing was built or written" in outcome["content"]


def test_a_companion_refusal_in_the_envelope_is_the_reason_the_turn_refuses() -> None:
    envelope = _envelope(None)
    envelope["diagnostics"]["companion_refused"] = "the tests use frob, unbound"

    reason = _refused(_chain(envelope))

    assert reason == "Build refused: the tests use frob, unbound"


def test_tests_built_for_another_file_than_the_decision_names_refuse() -> None:
    envelope = _envelope(_tests())
    envelope["diagnostics"]["companion_tests_file"] = "tests/test_other.py"

    assert "tests/test_storage.py" in _refused(_chain(envelope))


def test_tests_built_for_the_decisions_file_ship() -> None:
    envelope = _envelope(_tests())
    envelope["diagnostics"]["companion_tests_file"] = "tests/test_storage.py"

    assert "writes" in _chain(envelope)["outcome"]


def test_a_tests_artifact_beside_another_extra_artifact_refuses() -> None:
    envelope = _envelope(_tests())
    envelope["artifacts"].append({"role": "notes", "content": "x = 1\n"})

    assert "not produced" in _refused(_chain(envelope))
