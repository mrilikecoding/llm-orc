#!/usr/bin/env python3
"""build-round router — pick the round shape from the carried input (issue #100).

Head node of the retry loop's body (the ``spec`` node runs first). Round 1's
input is the turn itself; a rejected round whose tests collected and were
judged adequate carries them under the HELD TESTS sentinel (composed by
build_gated_envelope). The route is deterministic: sentinel present -> the
code-only held round (tests are the spec); a fresh round that edits a file
the gate knows whole (the same answer gather reports as prior_status
"known") -> the code-first round; else the full fresh TDD round.
The sentinel counts only as a column-0 line; a sentinel in user-authored
turn text worst-cases into a held round the gate rejects: degraded, never
a wrong accept. The ``spec`` node (existing_spec.py)
can also hand round 1 a held input of its own: on a fix-led turn the
workspace's failing test file is the spec, and that input carries it under
the same sentinel.

Emits JSON: {target, round_input}
"""

# /// llm-orc
# files = ["_helpers.py", "accept_gather.py"]
# ///

from __future__ import annotations

import json
import sys

from _helpers import deps as _deps
from _helpers import held_split as _held_split
from _helpers import payload as _payload
from _helpers import response as _response
from accept_gather import round_prior_status


def _spec_input(payload: dict[str, object]) -> str:
    """The held input the ``spec`` node composed, or "" (a failed or silent
    node is the empty answer, never a reason to stop routing)."""
    try:
        parsed = json.loads(_response(_deps(payload).get("spec", {})))
    except (json.JSONDecodeError, TypeError):
        return ""
    value = parsed.get("held_input") if isinstance(parsed, dict) else None
    return value if isinstance(value, str) else ""


def _fresh_edit_of_known_file(round_input: str) -> bool:
    """Whether gather will find the round's target whole in the workspace.
    Any failure to decide is "no": the round then routes as it always has."""
    try:
        status, _why = round_prior_status(round_input)
    except Exception:  # a router must always name a round
        return False
    return status == "known"


def _choose(round_input: str) -> str:
    # a column-0 marker line only (#84 review B2): a marker inside a file
    # body in view, or inside embedded model text, is indented
    if _held_split(round_input) is not None:
        return "build-code-round"
    if _fresh_edit_of_known_file(round_input):
        return "build-code-first-round"
    return "build-gated-round"


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    round_input = ""
    for key in ("input_data", "input"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            round_input = value
            break
    round_input = _spec_input(payload) or round_input
    print(json.dumps({"target": _choose(round_input), "round_input": round_input}))


if __name__ == "__main__":
    main()
