"""route_round sends a fresh edit of a file the gate knows whole to the
code-first round (docs/plans/2026-11-30-code-first-edit-round)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.unit.serving.test_serving_build_round import _HELD_MARKER

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
ROUTE = SCRIPTS / "route_round.py"
GATHER = SCRIPTS / "accept_gather.py"

_PRIOR = "def add_todo(todos, item):\n    todos.append(item)\n"


def _block(header: str, body: str) -> str:
    return f"assistant: [{header}]\n" + "".join(
        f"  {line}\n" for line in body.splitlines()
    )


def _turn(context: str, ask: str) -> str:
    return f"Conversation so far:\n{context}\n\nCurrent request: {ask}"


EDIT = _turn(_block("read todo.py", _PRIOR), "update todo.py to keep ids")
HELD = (
    f"{EDIT}\n\n[Previous round rejected: tests did not pass.]\n\n"
    f"{_HELD_MARKER}\n```python\ndef test_x():\n    assert add_todo([], 1) == 1\n```"
)


def _run(script: Path, payload: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _route(round_input: str, held_input: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"input": round_input}
    if held_input:
        spec = json.dumps({"held_input": held_input})
        payload["dependencies"] = {"spec": {"response": spec}}
    return _run(ROUTE, payload)


def test_a_fresh_edit_of_a_known_file_goes_code_first() -> None:
    out = _route(EDIT)
    assert out["target"] == "build-code-first-round"
    assert out["round_input"] == EDIT


def test_a_new_file_stays_on_the_released_round() -> None:
    new = _turn(_block("read other.py", _PRIOR), "write todo.py with add_todo")
    assert _route(new)["target"] == "build-gated-round"
    assert _route("Write is_even(n) in even.py")["target"] == "build-gated-round"


def test_an_edit_with_an_unknown_prior_stays_on_the_released_round() -> None:
    cut = _turn(_block("read todo.py (truncated)", "def add_todo("), "update todo.py")
    unplaced = _turn(_block("read lib/todo.py", _PRIOR), "update todo.py")
    listed = _turn(
        "assistant: [globbed **/*.py]\n  /work/proj/todo.py\n  /work/proj/x.py",
        "update todo.py",
    )
    for round_input in (cut, unplaced, listed):
        assert _route(round_input)["target"] == "build-gated-round", round_input


def test_a_held_round_stays_the_code_only_round_even_on_an_edit() -> None:
    assert _route(HELD)["target"] == "build-code-round"


def test_a_held_input_from_the_spec_node_stays_the_code_only_round() -> None:
    # an existing-tests turn: the spec node hands round 1 the workspace's tests
    assert _route(EDIT, held_input=HELD)["target"] == "build-code-round"


def test_garbage_or_empty_input_still_names_a_released_round() -> None:
    for payload in ({}, {"input": ""}, {"input": "\x00\x01 [[ ]]"}, {"input": 5}):
        assert _run(ROUTE, payload)["target"] == "build-gated-round", payload
    garbage = subprocess.run(
        [sys.executable, str(ROUTE)], input="not json", capture_output=True, text=True
    )
    assert json.loads(garbage.stdout)["target"] == "build-gated-round"


def test_an_error_while_deciding_routes_as_before() -> None:
    sys.path.insert(0, str(SCRIPTS))
    try:
        import route_round  # type: ignore[import-not-found]
    finally:
        sys.path.remove(str(SCRIPTS))
    with patch.object(route_round, "round_prior_status", side_effect=ValueError):
        assert route_round._choose(EDIT) == "build-gated-round"
    with patch.object(route_round, "round_prior_status", side_effect=RecursionError):
        assert route_round._choose(EDIT) == "build-gated-round"


_SPREAD = {
    "known": EDIT,
    "known, written": _turn(_block("wrote todo.py", _PRIOR), "update todo.py"),
    "known, nested": _turn(
        _block("read todo/storage.py", _PRIOR), "update todo/storage.py"
    ),
    "known, routed": _turn(
        _block("read todo.py", _PRIOR) + "The file for this request: todo.py\n",
        "add a docstring",
    ),
    "new": _turn(_block("read other.py", _PRIOR), "write todo.py with add_todo"),
    "no file named": _turn(_block("read todo.py", _PRIOR), "add a docstring"),
    "cut": _turn(_block("read todo.py (truncated)", "def a("), "update todo.py"),
    "unplaced": _turn(_block("read lib/todo.py", _PRIOR), "update todo.py"),
    "shared basename": _turn(
        _block("read todo.py", _PRIOR) + _block("read lib/todo.py", _PRIOR),
        "update todo.py",
    ),
    "listed only": _turn("assistant: [globbed py]\n  /w/todo.py", "update todo.py"),
    "bare": "update todo.py",
    "empty": "",
}


@pytest.mark.parametrize("name", sorted(_SPREAD))
def test_the_choice_agrees_with_what_gather_reports(name: str) -> None:
    """Code-first if and only if the round is fresh and gather's prior is known."""
    round_input = _SPREAD[name]
    routed = _route(round_input)
    gathered = _run(GATHER, {"input_data": routed["round_input"]})
    expected = "known" == gathered["prior_status"] and not gathered["held"]
    assert (routed["target"] == "build-code-first-round") is expected, name
    assert routed["target"] in ("build-code-first-round", "build-gated-round")


def test_the_spread_covers_both_choices() -> None:
    targets = {_route(text)["target"] for text in _SPREAD.values()}
    assert targets == {"build-code-first-round", "build-gated-round"}
