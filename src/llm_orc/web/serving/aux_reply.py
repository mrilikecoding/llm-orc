"""The serve's reply to OpenCode's toolless meta calls (title, summary)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def aux_reply(messages: Sequence[Any]) -> str:
    """A short plain-text reply for OpenCode's toolless meta calls (title /
    summary) — the last user message's subject, never the build pipeline."""
    for message in reversed(list(messages)):
        content = getattr(message, "content", None)
        if getattr(message, "role", None) == "user" and isinstance(content, str):
            words = content.strip().strip('"').split()
            return " ".join(words[:6]) if words else "Task"
    return "Task"
