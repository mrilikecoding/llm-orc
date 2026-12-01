#!/usr/bin/env python3
"""code-first round: the code-writer's candidate as code.

Reads the code_writer dependency (a child ensemble's execution record),
peels it to the terminal agent's text and extracts the code the same way
accept_gather does, and prints it as plain text so the next seat reads
code, not an escaped JSON record. Prints nothing when there is no code.
"""

# /// llm-orc
# files = ["_helpers.py", "accept_gather.py"]
# ///

from __future__ import annotations

import sys

from _helpers import deps as _deps
from _helpers import payload as _payload
from _helpers import response as _response
from _helpers import terminal as _terminal
from accept_gather import _extract_code


def main() -> None:
    data = _payload(sys.stdin.read().strip())
    text = _terminal(_response(_deps(data).get("code_writer", {})))
    print(_extract_code(text) if text.strip() else "")


if __name__ == "__main__":
    main()
