"""Builders for synthetic run directories shaped like the serve's records.

Only the fields the outcomes extract reads are written, so a change to an
unrelated field cannot break these tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def node(payload: dict[str, Any]) -> dict[str, Any]:
    return {"status": "success", "response": json.dumps(payload)}


def build_nodes(
    *,
    ask: str = "add a todo function",
    accept: object = True,
    reason: str = "tests pass and are adequate",
    prior_status: str | None = "new",
    prior_surface: str = "",
    existing_tests: str = "",
    target_file: str = "todo.py",
    requirement: str | None = None,
    gather: bool = True,
) -> dict[str, Any]:
    gather_payload: dict[str, Any] = {
        "ask": ask,
        "requirement": requirement if requirement is not None else ask,
        "target_file": target_file,
        "prior_surface": prior_surface,
        "existing_tests": existing_tests,
    }
    if prior_status is not None:
        gather_payload["prior_status"] = prior_status
    nodes: dict[str, Any] = {
        "executor": node({"tests_pass": True, "n_tests": 3}),
        "accept_gate": node({"accept": accept, "reason": reason}),
    }
    if gather:
        nodes["gather"] = node(gather_payload)
    return nodes


def routed_round(
    n: int, target: str = "build-gated-round", **kwargs: Any
) -> dict[str, Any]:
    return {
        "iteration": n,
        "loop": "build",
        "results": {
            "route": node({"target": target}),
            "dispatch": {"results": build_nodes(**kwargs)},
        },
    }


def unrouted_round(n: int, **kwargs: Any) -> dict[str, Any]:
    return {
        "iteration": n,
        "loop": "build",
        "results": build_nodes(prior_status=None, **kwargs),
    }


def write_request(
    runs: Path,
    run: str,
    serve: str,
    request: str,
    rounds: list[dict[str, Any]] | None,
) -> Path:
    directory = runs / run / serve / "state" / "artifacts" / "serving" / request
    directory.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {"ensemble": "serving", "results": {}}
    if rounds is not None:
        doc["loop_iterations"] = rounds
    path = directory / "execution.json"
    path.write_text(json.dumps(doc))
    return path
