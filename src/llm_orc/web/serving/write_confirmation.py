"""What counts as a client confirming a write (#155).

The serve emits a ``write`` tool_call; the client performs it and returns
the outcome as a tool result. A write is shipped only when that result is a
recognized success text. Everything else (an error, a refusal, an empty or
unrecognized text, no result at all) is "not confirmed": recognize success,
never enumerate failure, so an unknown shape falls to the loud side.

Kept out of ``serving_ensemble_caller`` for the same reason as
``grep_render``: the caller's rendered read block sits at the session token
budget, and the pairing logic there stays small.
"""

from __future__ import annotations

import re
from typing import Any

_LSP_HEADER = r"\n\nLSP errors detected in (?:this file, please fix|other files):\n"

# A client whose success text is not listed gets the honest "not confirmed"
# answer. Add a form only with a capture or the client's own source behind it.
_WRITE_SUCCESS_FORMS: tuple[re.Pattern[str], ...] = (
    # OpenCode: all 140 completed ``write`` tool parts in the recorded runs
    # (docs/plans/**/turn-*.jsonl) carry exactly the bare sentence, but all
    # of them had empty diagnostics. OpenCode 1.18.31's write tool builds
    # ``Wrote file successfully.`` and appends, per file with LSP
    # diagnostics, ``\n\nLSP errors detected in this file, please fix:\n``
    # (the written file) or ``\n\nLSP errors detected in other files:\n``
    # (up to five others) plus the report. No recorded capture of the
    # appended form yet. Only those two exact headers extend the sentence.
    re.compile(
        r"Wrote file successfully\."
        rf"(?:{_LSP_HEADER}(?:(?!{_LSP_HEADER})[\s\S])*)*"
    ),
    # Pi 0.85.1: the write tool's own source returns
    # ``Successfully wrote to ${path}`` (dist/core/tools/write.js). No
    # recorded success yet: the spike's write was refused before it ran.
    re.compile(r"Successfully wrote to [^\n]+"),
)


def write_result_confirms(result: Any) -> bool:
    """True only when a write tool result is a recognized success text."""
    if not isinstance(result, str):
        return False
    text = result.strip()
    return any(form.fullmatch(text) for form in _WRITE_SUCCESS_FORMS)
