#!/usr/bin/env python3
"""run-command shape, resolve node: the final command, after the targets seat.

Reads select's choice and the targets seat's answer. Anything but a ruff ask
passes through as select said it. For a ruff ask the seat's proposal is used
only when every path in it is one the user typed (a whole token of the ask,
after the quotes, backticks and sentence punctuation around it are stripped and
a leading ``./`` and a trailing ``/`` are dropped from both sides)
and the registry's path rule accepts it. Else the command is ``ruff check .``,
as before the seat, and ``rejected`` names why from a fixed list. The seat's
text never reaches a command or a reply, only a validated path token does.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from llm_orc.core.execution.effect_commands import EffectCommandError, render

# The closed reasons a proposal is not used ("" when it was, or was empty).
UNAVAILABLE = "seat_unavailable"
NOT_CLOSED = "not_closed_form"
NOT_IN_ASK = "not_in_ask"
NOT_A_PATH = "not_a_path"

_EDGE = "\"'`,;:!?()[]{}<>"


def _json(text: Any) -> dict[str, Any]:
    try:
        data = json.loads(text) if isinstance(text, str) else None
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _bare(token: str) -> str:
    """``token`` without the quotes, backticks and sentence punctuation around
    it. One trailing full stop goes too, unless it ends a ``..`` or a ``/.``."""
    while True:
        text = token.strip(_EDGE)
        if len(text) > 1 and text.endswith(".") and text[-2] not in "./":
            text = text[:-1]
        if text == token:
            return text
        token = text


def _proposed(seat: Any) -> list[Any] | str:
    """The seat's ``paths`` list, or the reason it is not the closed form."""
    if not isinstance(seat, dict) or not isinstance(seat.get("response"), str):
        return UNAVAILABLE
    if not seat["response"].strip():
        return UNAVAILABLE
    form = _json(seat["response"])
    paths = form.get("paths")
    if set(form) != {"paths"} or not isinstance(paths, list):
        return NOT_CLOSED
    if not all(isinstance(path, str) for path in paths):
        return NOT_CLOSED
    return paths


def _normal(path: str) -> str:
    path = _bare(path)
    path = path[2:] if path.startswith("./") else path
    return path.rstrip("/") or "."


def _targets(ask: str, proposed: list[str]) -> list[str] | str:
    """The paths to run, or the reason the proposal is rejected whole."""
    tokens = {_normal(token) for token in ask.split()}
    paths = [_normal(path) for path in proposed]
    if not all(path in tokens for path in paths):
        return NOT_IN_ASK
    try:
        render("ruff_check", {"paths": paths})
    except EffectCommandError:
        return NOT_A_PATH
    return [] if "." in paths else paths


def resolve(selected: dict[str, Any], seat: Any) -> dict[str, Any]:
    if not selected.get("ok") or not selected.get("ask_targets"):
        return {**selected, "rejected": ""}
    whole = {**selected, "args": {"paths": []}}
    proposal = _proposed(seat)
    if isinstance(proposal, str):
        return {**whole, "rejected": proposal}
    paths = _targets(str(selected.get("ask", "")), proposal)
    if isinstance(paths, str):
        return {**whole, "rejected": paths}
    return {**whole, "args": {"paths": paths}, "rejected": ""}


def from_dependencies(deps: Any) -> dict[str, Any]:
    """resolve over the dependency results the engine hands the script."""
    deps = deps if isinstance(deps, dict) else {}
    selected = deps.get("select")
    chosen = _json(selected.get("response") if isinstance(selected, dict) else 0)
    return resolve(chosen, deps.get("targets"))


def main() -> None:
    data = _json(sys.stdin.read().strip())
    print(json.dumps(from_dependencies(data.get("dependencies"))))


if __name__ == "__main__":
    main()
