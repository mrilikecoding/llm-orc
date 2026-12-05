#!/usr/bin/env python3
"""build-gated terminal — emit an ADR-024 envelope with the accept verdict (WP-D8).

Terminal node of the gated build shape. Carries the code deliverable
(``artifacts[0]`` / ``primary``, extracted from the code_writer seat) and the
accept-gate verdict (``accept`` / ``accept_reason`` / signal booleans) in the
ADR-024 ``diagnostics``, so the serving marshal consumes a faithful structured
artifact and the client sees the accept/another-round decision (ODP-2: the client
owns the loop). The surviving ADR-024 container shape is preserved; the retired
``calibration_verdict`` / ``audit_findings`` subfields stay absent (Cycle-8
collapse preservation).
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import json
import sys

from _helpers import HELD_TESTS_MARKER as _HELD_MARKER
from _helpers import deps as _deps
from _helpers import embed_block as _embed_block
from _helpers import embed_lines as _embed_lines
from _helpers import extract_code as _extract_code
from _helpers import payload as _payload
from _helpers import response as _response
from _helpers import terminal as _terminal


_UNVERIFIED_REASON = "verified code unavailable; nothing was written"


def _executor_result(deps: dict[str, object]) -> dict[str, object]:
    try:
        parsed = json.loads(_response(deps.get("executor", {})))
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _executed_code(deps: dict[str, object]) -> str | None:
    """The code the executor ran, echoed back (#181), or None when the
    executor's output is unreadable or carries no string ``code``.

    accept_gather repairs the candidate (injected workspace imports,
    trimmed trailing prose) before the suite runs, and the executor echoes
    the result. Never stringified: a non-string is not the verified code."""
    code = _executor_result(deps).get("code")
    return code if isinstance(code, str) else None


def _deliverable_code(deps: dict[str, object], executed: str | None) -> str:
    """What the envelope carries: the executed code when there is one. The
    raw extraction is only the fallback for a round with no executed code,
    and such a round can never be accepted (see main)."""
    if executed is not None:
        return executed
    return _extract_code(
        _terminal(_response(deps.get("code_writer", {}))), drop_test_blocks=True
    )


def _existing_tests(deps: dict[str, object]) -> list[str]:
    """The existing-tests check's answer as ``[kind, *tokens]`` for the reply
    to say, or ``[]`` when there is nothing to say (the node is not wired, or
    found nothing). A node that is wired and dead or unreadable says it could
    not check. Tokens are the strict-alphabet
    strings the node emits; ``emit.py`` checks them again."""
    if "existing_check" not in deps:
        return []
    try:
        parsed = json.loads(_response(deps.get("existing_check", {})))
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if not isinstance(parsed, dict):
        # wired but dead (a crash, a timeout) or unreadable: the check
        # said nothing, which is not the same as nothing to say
        return ["unchecked", "(a test file)"]
    kind = parsed.get("existing_kind")
    key = {"regressed": "existing_failed", "unchecked": "existing_files"}.get(
        str(kind)
    )
    items = parsed.get(key) if key else None
    if kind == "unchecked" and not items:
        items = ["(a test file)"]
    if not isinstance(items, list) or not items:
        return []
    return [str(kind), *(str(item) for item in items)]


def _verdict(deps: dict[str, object]) -> dict[str, object]:
    try:
        parsed = json.loads(_response(deps.get("accept_gate", {})))
    except (json.JSONDecodeError, TypeError):
        parsed = {}
    return parsed if isinstance(parsed, dict) else {}


def _gather_flag(deps: dict[str, object], name: str) -> bool:
    """A boolean of gather's output (build-code-round wires gather in as an
    envelope dep; the fresh round has no gather dep here), False when
    absent or unreadable."""
    try:
        parsed = json.loads(_response(deps.get("gather", {})))
    except (json.JSONDecodeError, TypeError):
        return False
    return bool(parsed.get(name, False)) if isinstance(parsed, dict) else False


def _held_round(deps: dict[str, object]) -> bool:
    """Whether this round ran held — the round's mode is only knowable live
    from the envelope diagnostics."""
    return _gather_flag(deps, "held")


_FIXTURE_NOTE_NAMES = 5


def _unprovided_fixtures(executor: dict[str, object]) -> list[str]:
    """The fixture names the executor says the gate refused to provide;
    identifiers only, anything else is dropped."""
    raw = executor.get("fixtures_unprovided", [])
    if not isinstance(raw, list):
        return []
    return [n for n in raw if isinstance(n, str) and n.isidentifier()]


def _fixture_note(names: list[str]) -> str:
    """One bounded line telling the test-writer which fixtures cannot be
    used (#182)."""
    shown = ", ".join(n[:40] for n in names[:_FIXTURE_NOTE_NAMES])
    more = "..." if len(names) > _FIXTURE_NOTE_NAMES else ""
    return (
        f"The tests need fixtures this gate does not provide ({shown}{more});"
        " write tests that use only tmp_path or no fixtures."
    )


def _companion(deps: dict[str, object]) -> dict[str, object]:
    """The companion node's verdict (#123): ``{}`` when the node is absent,
    failed, or says this is no companion turn."""
    try:
        parsed = json.loads(_response(deps.get("companion", {})))
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(parsed, dict) or not parsed.get("companion"):
        return {}
    return parsed


def _participation_note(kind: str, name: str, unchanged: bool) -> str:
    """The retry note's last sentence after a participation refusal (#84),
    true of its case: only an edit speaks of the file as it was, an
    unfinished control asks for new tests and makes no claim about the
    file, and a refusal new tests cannot cure (the file not read whole, a
    place that cannot be told, the budget) asks for nothing (N-4)."""
    if unchanged or kind == "unchanged":
        # the code is what has to move: both seats are told so
        return (
            f" The previous round left {name} unchanged."
            f" Write code that changes {name} as requested, and tests"
            f" that fail on {name} as it was and pass only once the"
            f" change is made.]"
        )
    if kind == "untouched":
        return (
            f" Regenerate the tests: they never use {name}; write tests that"
            f" use it and pass only once it does what was asked.]"
        )
    if kind == "untouched_edit":
        return (
            f" Regenerate the tests: they never use {name}; write tests that"
            f" use it, fail on {name} as it was and pass only once the"
            f" requested change is made.]"
        )
    if kind in ("prior_passes", ""):
        return (
            f" Regenerate the tests: they pass on {name} as it was. Write"
            f" tests that call what the request adds or changes in {name}"
            f" and check what it returns or does.]"
        )
    if kind == "prior_unfinished":
        return " Regenerate the tests.]"
    return "]"


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    deps = _deps(payload)
    executed = _executed_code(deps)
    code = _deliverable_code(deps, executed)
    verdict = _verdict(deps)
    summary = code.splitlines()[0][:80] if code.strip() else "code deliverable"

    diagnostics = {
        "ensemble": "build-gated",
        "accept": bool(verdict.get("accept", False)),
        "accept_reason": str(verdict.get("reason", "")),
        "tests_pass": bool(verdict.get("tests_pass", False)),
        "tests_adequate": bool(verdict.get("tests_adequate", False)),
        "held_round": _held_round(deps),
    }
    if diagnostics["accept"] and not (executed and executed.strip()):
        # accept is a claim about the shipped bytes; with no verified code in
        # hand there is nothing to claim it about, whatever the gate said
        diagnostics["accept"] = False
        diagnostics["accept_reason"] = _UNVERIFIED_REASON
    only_additions = _executor_result(deps).get("only_additions_tested")
    if diagnostics["accept"] and isinstance(only_additions, list) and only_additions:
        # #84 detector: every test passed on the file as it was plus the
        # names the change adds. Only an accepted round says so; the reply
        # to the user states it.
        diagnostics["only_additions_tested"] = [str(n) for n in only_additions]
    existing = _existing_tests(deps)
    if diagnostics["accept"] and existing:
        # the check never changes the verdict; an accepted round says so
        diagnostics["existing_tests"] = existing
    artifacts = [
        {
            "content_type": "text/x-python",
            "content": code,
            "summary": summary,
        }
    ]
    companion = _companion(deps)
    if companion and diagnostics["accept"]:
        # #123: an accepted round of a build-then-tests ask also carries its
        # tests file, content only (the destination is the ask's, never the
        # seat's), or the reason it cannot: that refuses the whole turn.
        diagnostics["companion_tests_file"] = str(companion.get("tests_file", ""))
        content = companion.get("content")
        if isinstance(content, str) and content.strip():
            artifacts.append(
                {
                    "content_type": "text/x-python",
                    "role": "tests",
                    "content": content,
                    "summary": "tests",
                }
            )
        else:
            diagnostics["companion_refused"] = str(
                companion.get("refused") or "the tests file could not be built"
            )[:300]
    if not diagnostics["accept"]:
        # the bounded retry round's carry REPLACES the next iteration's
        # input (loop primitive semantics), so compose turn + evidence here
        executor = _executor_result(deps)
        # model-written text is embedded so no line of it starts at column 0,
        # where a reader would take it for a serve marker (#84 review B2)
        report = _embed_lines(str(executor.get("report", "")))
        reason = _embed_lines(str(diagnostics["accept_reason"]))
        tests = str(executor.get("tests", ""))
        n_tests = int(executor.get("n_tests", 0) or 0)
        unprovided = _unprovided_fixtures(executor)
        participates = bool(executor.get("participates", True))
        held = bool(
            diagnostics["tests_adequate"]
            and n_tests > 0
            and tests.strip()
            and not unprovided
        )
        if _gather_flag(deps, "existing_tests"):
            # #182: the workspace's own tests, already in this input under
            # the HELD marker with the existing-tests note right before it,
            # stay the spec. No second HELD block (the marker read is the
            # last one, and the note must stay right before it), and no
            # seat is told to regenerate them.
            diagnostics["retry_input"] = (
                f"{payload.get('input_data', '')}\n\n"
                f"[Previous round rejected: {reason}."
                f" Executor report: {report}."
                f" The workspace's own tests above are still the spec;"
                f" write code that passes them.]"
            )
        elif unprovided:
            # no code can satisfy a test the gate will not call (#182): the
            # test-writer, not the code-writer, has to change
            diagnostics["retry_input"] = (
                f"{payload.get('input_data', '')}\n\n"
                f"[Previous round rejected: {reason}."
                f" Executor report: {report}."
                f" {_fixture_note(unprovided)}"
                f" Regenerate, fixing the failing tests or wrong expectations.]"
            )
        elif not participates:
            # #84: the tests passed but did not need the deliverable (empty
            # control) or did not need the edit (the file as it was). They
            # are not a spec worth holding: holding them refused the same
            # tests again in round 2. No HELD marker, so the router picks
            # the fresh round and the test-writer runs again.
            change = _participation_note(
                str(executor.get("participation_kind", "")),
                str(executor.get("target_file", "")) or "the file",
                bool(executor.get("candidate_unchanged")),
            )
            diagnostics["retry_input"] = (
                f"{payload.get('input_data', '')}\n\n"
                f"[Previous round rejected: {reason}."
                f" Executor report: {report}.{change}"
            )
        elif held:
            # TDD retry (issue #100): the round's tests collected, ran, and
            # were judged adequate — they ARE the spec; round 2 holds them
            # fixed and regenerates only the code (route dispatches on the
            # marker to the held round)
            diagnostics["retry_input"] = (
                f"{payload.get('input_data', '')}\n\n"
                f"[Previous round rejected: {reason}."
                f" Executor report: {report}."
                f" The tests below are the spec; write code that passes them.]\n\n"
                f"{_HELD_MARKER}\n```python\n{_embed_block(tests)}\n```"
            )
        else:
            diagnostics["retry_input"] = (
                f"{payload.get('input_data', '')}\n\n"
                f"[Previous round rejected: {reason}."
                f" Executor report: {report}."
                f" Regenerate, fixing the failing tests or wrong expectations.]"
            )

    envelope = {
        "status": "success",
        "primary": code,
        "structured": {"content": code},
        "artifacts": artifacts,
        "diagnostics": diagnostics,
    }
    print(json.dumps(envelope))


if __name__ == "__main__":
    main()
