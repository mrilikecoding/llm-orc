#!/usr/bin/env python3
"""build-round router — pick the round shape from the carried input (issue #100).

Head node of the retry loop's body (the ``spec`` node runs first). Round 1's
input is the turn itself; a rejected round whose tests collected and were
judged adequate carries them under the HELD TESTS sentinel (composed by
build_gated_envelope). The route is deterministic: sentinel present -> the
code-only held round (tests are the spec), else the full fresh TDD round. A
sentinel in user-authored turn text worst-cases into a held round the gate
rejects: degraded, never a wrong accept. The ``spec`` node (existing_spec.py)
can also hand round 1 a held input of its own: on a fix-led turn the
workspace's failing test file is the spec, and that input carries it under
the same sentinel.

Emits JSON: {target, round_input}
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import json
import sys

from _helpers import HELD_TESTS_MARKER as _HELD_MARKER
from _helpers import deps as _deps
from _helpers import payload as _payload
from _helpers import response as _response


def _spec_input(payload: dict[str, object]) -> str:
    """The held input the ``spec`` node composed, or "" (a failed or silent
    node is the empty answer, never a reason to stop routing)."""
    try:
        parsed = json.loads(_response(_deps(payload).get("spec", {})))
    except (json.JSONDecodeError, TypeError):
        return ""
    value = parsed.get("held_input") if isinstance(parsed, dict) else None
    return value if isinstance(value, str) else ""


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    round_input = ""
    for key in ("input_data", "input"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            round_input = value
            break
    round_input = _spec_input(payload) or round_input
    target = (
        "build-code-round" if _HELD_MARKER in round_input else "build-gated-round"
    )
    print(json.dumps({"target": target, "round_input": round_input}))


if __name__ == "__main__":
    main()
