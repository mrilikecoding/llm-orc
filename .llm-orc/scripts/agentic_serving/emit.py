#!/usr/bin/env python3
"""Serving marshal — emit node (client permission seam).

Terminal node of the serving ensemble: emits the serve outcome the caller maps
onto the client permission seam — a file-write for a valid build deliverable, a
prose finish otherwise (scenarios.md "Per-Turn Serving Handler"; ADR-046 §1,
ADR-034 re-homes the Client-Tool-Action Terminal). A build deliverable the
form-gate refused degrades to a prose finish carrying the refusal reason: the
serve never writes a deliverable that failed destination-validity.

Recap grounding (#133/#134): every reject/refuse terminal below carries one of
the module-level prefixes in ``TERMINALS`` (never a literal duplicated at the
call site), so the caller-side ask-outcome ledger can recognize it on the wire.
A read/glob refusal picks its prefix from whether THIS turn carried a build ask
(``is_build_ask``, threaded from classify) — the same failure renders
identically (``build=False``) whether it answers a build ask's discovery round
or a bare-symbol explain's, so the prefix itself is what tells the ledger
whether a build outcome may be attributed at all.

    routing failed (#152):       {"finish": true, "content": "Refused: serving pipeline error: <reason>"}
    read failed (build ask):     {"finish": true, "content": "Build refused: <read_failed reason>"}
    read failed (non-build ask): {"finish": true, "content": "Refused: <read_failed reason>"}
    glob failed (build ask):     {"finish": true, "content": "Build refused: <glob_failed reason>"}
    glob failed (non-build ask): {"finish": true, "content": "Refused: <glob_failed reason>"}
    needs files:      {"finish": false, "reads": ["<path>", ...]}
    needs glob:       {"finish": false, "glob": "<stem>"}
    needs run:        {"finish": false, "run": "<command>"}
    not grounded:     {"finish": true, "content": "No `<target>` in this session..."}
    recall answer:    {"finish": true, "content": "<deterministic ledger answer>"}
    seat contract:    {"finish": true, "content": "Seat contract not met: <reason>"}
    accept gate:      {"finish": true, "content": "Another round needed: <reason>"}
    build + valid:    {"finish": false, "file": "<path>", "content": "<source>"}
    build + invalid:  {"finish": true, "content": "Build refused: <reason>"}
    non-build:        {"finish": true, "content": "<prose>"}

The read/glob/run branches are mutually exclusive by construction — classify
routes each turn to exactly one seam — so their order below only mirrors the
failure-before-request style, never resolves a real conflict.

#155 adds two refuse terminals that reuse existing prefixes rather than
adding table entries: a pipeline-read failure (``REFUSED_PREFIX``, never
mints — an unreadable shape or form_gate makes ``is_build_ask``
unknowable) and a dead seat-side gate on a build turn
(``BUILD_REFUSED_PREFIX``, mints ``refused`` — routing succeeded by
construction, so ``is_build_ask`` is known).

#174 adds a third, the seat itself dying rather than its gate: consumed
exactly where content ships (the prose-finish branch and the build write
path), never as a turn-wide precondition, so a dead placeholder seat on a
delegation/prose route (one whose answer rides the routing decision and
never touches the seat terminal) still answers normally. Selects between
the same two existing prefixes by ``is_build_ask`` (never ``build`` —
routing can be False on a build ask's own discovery round).

"""

from __future__ import annotations

import json
import re
import sys
from typing import NamedTuple

# grounded-explain design (docs/plans/2026-07-12-grounded-explain-design.md):
# a deterministic, non-speculative honest message — never "Refused:", since
# nothing was requested and refused; the turn is answered honestly instead of
# guessed. classify supplies the target basename via ``not_grounded``.
_NOT_GROUNDED_MESSAGE = (
    "No `{target}` in this session (no successful build or read of it), so "
    "I can't explain its internals without guessing. If it's in your "
    "workspace, ask me to read it."
)
# minor 3 (review round 1, #145): when classify recorded an ATTEMPT reason
# for this exact target (``not_grounded_reason``, threaded from
# _visibility's ``attempted`` dict — a prior turn's build read that
# refused as oversize/failed/over-budget), the honest message must not
# suggest the very action that just failed. States the recorded reason
# instead of the generic "ask me to read it" invitation.
_NOT_GROUNDED_WITH_REASON_MESSAGE = (
    "No `{target}` in this session: {reason}, so I can't explain its "
    "internals without guessing."
)


class Terminal(NamedTuple):
    """One emit reject/refuse terminal: its wire PREFIX and its ask-outcome-
    ledger MINTING classification (review round 2 major 3 — the project's
    behavior-migrates-downward doctrine applied to emit). Every reject/
    refuse terminal emit can produce declares both here, in ONE place, so
    the caller-side invariant test iterating ``TERMINALS`` catches a newly
    added terminal that doesn't declare (or mis-declares) how the ledger
    should read it, instead of drifting from a hand-maintained parallel
    list. ``mints`` is ``""`` for a terminal that never contributes a
    build-outcome ledger entry (a refusal on a turn that carried no build
    signal — never attributed to a gate the record doesn't support).
    """

    prefix: str
    mints: str


# Recap grounding (docs/plans/2026-07-17-recap-grounding-design.md, #133/#134):
# the prefix-stable templates a build ask degrades to when nothing shipped
# for it — exported so the caller-side ask-outcome ledger can recognize a
# REJECTED/REFUSED entry from the serve's own wire messages, never a
# duplicated regex guessing at this wording. Every prefix is anchored at
# message start only (a startswith check, never equality — the reason text
# after it varies).
#
# Known bound (wrong-accept-hunt target 3): the caller loads these dynamically
# from THIS project's current emit.py at request time (never a version pinned
# into a session), so a session that merely spans a long-running process with
# no restart always matches the live prefix text. The one real skew case is
# changing this literal text itself in a way old wire messages (already
# rendered into a client's history before the edit) won't match — the ledger
# then silently under-reports that one old rejection as "no outcome" rather
# than misreporting it, which is the safe direction to fail. Never rename
# these constants without also considering that old-session cost.
SEAT_CONTRACT_REJECT_PREFIX = "Seat contract not met: "
ACCEPT_GATE_REJECT_PREFIX = "Another round needed: "
# Review round 2 new blocker 2: the invariant is "a ledger entry may claim a
# build outcome only when the turn carried a build ask" — the wire-only
# ledger means the PREFIX itself must encode build-ness, since a read/glob
# refusal renders identically (build=False) whether it answers a build ask's
# discovery round or a bare-symbol explain's. BUILD_REFUSED_PREFIX is used
# EXACTLY on refusal paths where the turn carried classify's build signal
# (threaded as ``is_build_ask``); REFUSED_PREFIX (below) is everything else
# and never mints a ledger entry.
#
# Known historical bound: wire text from a session predating this split (the
# plain "Refused: " prefix) will not mint a refused entry on replay — the
# same safe-direction-to-fail bound already recorded for the other prefixes
# above (a session spanning a template-wording change under-reports, never
# misreports).
BUILD_REFUSED_PREFIX = "Build refused: "
REFUSED_PREFIX = "Refused: "

TERMINALS: dict[str, Terminal] = {
    "seat_contract": Terminal(SEAT_CONTRACT_REJECT_PREFIX, "rejected_contract"),
    "accept_gate": Terminal(ACCEPT_GATE_REJECT_PREFIX, "rejected_gate"),
    "build_refused": Terminal(BUILD_REFUSED_PREFIX, "refused"),
    "refused": Terminal(REFUSED_PREFIX, ""),
}


def _deps(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data.get("dependencies", {}) if isinstance(data, dict) else {}


def _response(dep: object) -> str:
    # A failed or skipped dependency (fail-closed-composition rule 2) is
    # now present with an explicit "response": None rather than vanishing
    # from the dependencies dict — dict.get's default only covers an
    # ABSENT key, so a bare ``.get("response", "")`` still hands `None`
    # through here on a present-but-null value. _readable_gate already
    # catches the resulting TypeError, but the accessor should not rely
    # on that.
    return (dep.get("response") or "") if isinstance(dep, dict) else ""


def _seam_outcome(gated: dict) -> dict | None:
    """The issue-#83 delegation-seam outcome, or ``None`` when the turn
    rides no seam (a build/prose turn). Failures refuse honestly before any
    request fires — one round per seam per turn, never a re-request.

    Review round 2 new blocker 2: a read/glob refusal mints a BUILD-scoped
    ledger entry only when the turn carried classify's build signal
    (``is_build_ask``, threaded from classify through resolve/shape/
    form_gate) — the SAME refusal shape (build=False) otherwise answers a
    bare-symbol explain's discovery round, which is never a build ask.
    """
    node_failed = str(gated.get("node_failed", ""))
    if node_failed:
        # #155: the SHAPE node could not be read, so the routing decision,
        # every delegation request and the deliverable all came from an
        # unreadable source — nothing this turn is trustworthy. Refuses
        # before every other outcome, with the same non-minting prefix and
        # the same reason as routing_failed below: a broken pipeline makes
        # is_build_ask unknowable.
        #
        # Deliberately NOT where the seat-gate failure goes. Review found
        # that treating them alike refused eight routes the seat contract
        # has no bearing on: it is a vacuous echo on every non-build route,
        # so its death cannot change those outcomes but was killing the
        # turn anyway.
        prefix = TERMINALS["refused"].prefix
        return {
            "finish": True,
            "content": (
                f"{prefix}serving pipeline error: {node_failed}; "
                f"nothing was built or written"
            ),
        }
    routing_failed = str(gated.get("routing_failed", ""))
    if routing_failed:
        # #152 fail-closed routing: no readable routing decision — the seat
        # dispatched on a failed decision, so no content-bearing route is
        # trustworthy; refuse before every other outcome. Always the plain
        # non-minting prefix: an unreadable decision makes ``is_build_ask``
        # unknowable, and the ledger doctrine is under-report, never
        # misreport.
        prefix = TERMINALS["refused"].prefix
        return {"finish": True, "content": f"{prefix}{routing_failed}"}
    is_build_ask = bool(gated.get("is_build_ask", False))
    refused = TERMINALS["build_refused"] if is_build_ask else TERMINALS["refused"]
    read_failed = str(gated.get("read_failed", ""))
    if read_failed:
        return {"finish": True, "content": f"{refused.prefix}{read_failed}"}
    glob_failed = str(gated.get("glob_failed", ""))
    if glob_failed:
        # issue #83 discovery: zero or ambiguous candidates refuse honestly.
        return {"finish": True, "content": f"{refused.prefix}{glob_failed}"}
    needs_files = gated.get("needs_files") or []
    if needs_files:
        # delegate the file reads to the client permission seam.
        return {"finish": False, "reads": list(needs_files)}
    needs_self_files = gated.get("needs_self_files") or []
    if needs_self_files:
        # #144 serve-native self-reference: the caller reads the serve's
        # own script server-side — never a client tool call.
        return {"finish": False, "self_reads": list(needs_self_files)}
    needs_grep = str(gated.get("needs_grep", ""))
    if needs_grep:
        # #121 content-grep: delegate ONE def-anchored search round.
        return {"finish": False, "grep": needs_grep}
    needs_glob = str(gated.get("needs_glob", ""))
    if needs_glob:
        # issue #83 discovery: delegate one workspace listing.
        return {"finish": False, "glob": needs_glob}
    needs_run = str(gated.get("needs_run", ""))
    if needs_run:
        # issue #83 run half: delegate one closed-template test run.
        return {"finish": False, "run": needs_run}
    not_grounded = str(gated.get("not_grounded", ""))
    if not_grounded:
        # grounded-explain design: the target named in an explain turn has
        # no visible build or read on the wire — the explainer seat was
        # never called, so there is no speculation path to guard here.
        not_grounded_reason = str(gated.get("not_grounded_reason", ""))
        if not_grounded_reason:
            message = _NOT_GROUNDED_WITH_REASON_MESSAGE.format(
                target=not_grounded, reason=not_grounded_reason
            )
        else:
            message = _NOT_GROUNDED_MESSAGE.format(target=not_grounded)
        return {"finish": True, "content": message}
    recall_answer = str(gated.get("recall_answer", ""))
    if recall_answer:
        # #82 deep recall: the deterministic ordinal-selection answer, composed
        # by classify from the chronological ledger. No seat, no guessing.
        return {"finish": True, "content": recall_answer}
    return None


_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _dropped_sentence(dropped: object) -> str:
    """The sentence that says which generated tests were left out, or ``""``
    when none were. Names reach the wire only when every one is a plain
    identifier; otherwise the count stands alone."""
    if not isinstance(dropped, list) or not dropped:
        return ""
    noun = "test" if len(dropped) == 1 else "tests"
    sentence = (
        f"Left out {len(dropped)} generated {noun} that did not pass when run "
        f"against the existing code"
    )
    if all(isinstance(n, str) and _IDENTIFIER_RE.fullmatch(n) for n in dropped):
        return f"{sentence}: {', '.join(dropped)}."
    return f"{sentence}."


_FILE_NAME_RE = re.compile(r"[\w.\-]+")
# what the sentence shows of the names, whatever the envelope carries
_SHOWN_NAMES = 5
_SHOWN_NAME_LENGTH = 40


def _added_names(added: list[object]) -> str:
    """The names the sentence lists: the first few, each cut short, shown only
    when every one is a plain identifier; ``and more`` when others exist."""
    head = added[: _SHOWN_NAMES + 1]
    shown = [n[:_SHOWN_NAME_LENGTH] if isinstance(n, str) else n for n in head]
    if not all(isinstance(n, str) and _IDENTIFIER_RE.fullmatch(n) for n in shown):
        return "new names"
    listed = ", ".join(str(n) for n in shown[:_SHOWN_NAMES])
    return f"{listed} and more" if len(added) > _SHOWN_NAMES else listed


def _additions_sentence(added: object, file: str) -> str:
    """The sentence that says an edit's tests pass with only the names it adds,
    or ``""`` when nothing was reported. The names come from model-written
    code: they are shown only when every one is a plain identifier, and the
    file only by its basename."""
    if not isinstance(added, list) or not added:
        return ""
    base = file.replace("\\", "/").rsplit("/", 1)[-1]
    where = base if _FILE_NAME_RE.fullmatch(base) else "the file"
    return (
        f"Note: this adds {_added_names(added)} to {where}. Its tests pass with "
        f"only those added, so they show no other change to {where}."
    )


_EXISTING_SHOWN = 3
_EXISTING_PATH_RE = re.compile(r"[A-Za-z0-9_./-]{1,100}")
_EXISTING_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,59}")
_PATH_PLACEHOLDER = "(a test file)"
_NAME_PLACEHOLDER = "(a test)"


def _existing_token(item: object) -> str:
    """One path or test id of the existing-tests notice, as the wire may
    carry it: ASCII path and identifier names of bounded length (the node
    has already cut anything else, so this holds whatever arrives)."""
    if not isinstance(item, str):
        return _PATH_PLACEHOLDER
    path, *names = item.split("::")
    shown = [path if _EXISTING_PATH_RE.fullmatch(path) else _PATH_PLACEHOLDER]
    for name in names:
        ok = name == _NAME_PLACEHOLDER or _EXISTING_NAME_RE.fullmatch(name)
        shown.append(name if ok else _NAME_PLACEHOLDER)
    return "::".join(shown)


def _listed(items: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``, ``a, b, c and N more``."""
    head = items[:_EXISTING_SHOWN]
    rest = len(items) - len(head)
    if rest > 0:
        return f"{', '.join(head)} and {rest} more"
    if len(head) > 1:
        return f"{', '.join(head[:-1])} and {head[-1]}"
    return head[0]


def _existing_tests_sentence(existing: object) -> str:
    """The sentence that says an accepted edit breaks a test the workspace
    already had, or that the check could not be made, or ``""``. ``existing``
    is ``[kind, *tokens]`` from the existing-tests check; only the two kinds
    below say anything and every token is checked again here."""
    if not isinstance(existing, list) or len(existing) < 2:
        return ""
    kind, *items = existing
    tokens = [_existing_token(item) for item in items]
    if kind == "regressed":
        # true whether or not the client applies the write
        files = [t for t in tokens if "::" not in t]
        tests = [t for t in tokens if "::" in t]
        parts = []
        if tests:
            verbs = "passes on the file as it is and fails"
            if len(tests) > 1:
                verbs = "pass on the file as it is and fail"
            parts.append(f"{_listed(tests)} {verbs} with this change.")
        if files:
            verbs = "loads on the file as it is and fails to load"
            if len(files) > 1:
                verbs = "load on the file as it is and fail to load"
            parts.append(f"{_listed(files)} {verbs} with this change.")
        return " ".join(parts)
    if kind == "unchecked":
        return (
            f"The existing tests in {_listed(tokens)} could not be checked "
            "against this change."
        )
    return ""


def _write_outcome(gated: dict, content: str) -> dict:
    """A valid build's client write. Several files (#123) go as ``writes``
    with deliberately NO top-level ``file``/``content``: a caller that does
    not know ``writes`` refuses as an unrecognized outcome instead of
    shipping the first file alone."""
    if gated.get("deliverables"):
        outcome: dict = {"finish": False, "writes": gated["deliverables"]}
    else:
        outcome = {
            "finish": False,
            "file": gated.get("file", "solution.py"),
            "content": content,
        }
    # the sentences ahead of the write call: tests left out, and an edit
    # whose tests check only the names it adds
    sentences = [
        _dropped_sentence(gated.get("tests_dropped")),
        _additions_sentence(
            gated.get("only_additions_tested"), str(gated.get("file", ""))
        ),
        _existing_tests_sentence(gated.get("existing_tests")),
    ]
    preamble = " ".join(s for s in sentences if s)
    if preamble:
        outcome["preamble"] = preamble
    return outcome


def _readable_gate(dep: object) -> dict | None:
    """The form_gate node's output, or ``None`` when it cannot be read (#155).

    Positive recognition on ``valid``, which ``form_gate.main`` emits on
    every path — build and non-build alike, from a single ``print`` with
    no early return. The engine's wrap for a dead serving node carries
    ``success``/``data``/``error``/``agent_requests``, disjoint from it.

    This has to run BEFORE any field is read off the result, because the
    old ``except: gated = {}`` is not merely unhandled — ``{}`` answers
    every subsequent question plausibly (``build=False``, ``content=""``,
    no refusal reason), so the non-build branch printed
    ``{"finish": true, "content": ""}``. A failure was converted into a
    well-formed success the client cannot distinguish from "the model had
    nothing to say".
    """
    try:
        parsed = json.loads(_response(dep))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or "valid" not in parsed:
        return None
    return parsed


def main() -> None:
    deps = _deps(sys.stdin.read().strip())
    readable = _readable_gate(deps.get("form_gate", {}))
    if readable is None:
        # Non-minting prefix, for #152's reason: with the pipeline itself
        # unreadable, ``is_build_ask`` is unknowable, and the ledger
        # doctrine is under-report rather than misreport.
        prefix = TERMINALS["refused"].prefix
        print(
            json.dumps(
                {
                    "finish": True,
                    "content": (
                        f"{prefix}serving pipeline error: the form gate node "
                        f"returned unreadable output; nothing was built or "
                        f"written"
                    ),
                }
            )
        )
        return
    gated = readable

    build = bool(gated.get("build", False))
    content = str(gated.get("content", ""))
    accept = gated.get("accept")
    seat_admitted = gated.get("seat_admitted")
    is_build_ask = bool(gated.get("is_build_ask", False))

    seat_gate_failed = str(gated.get("seat_gate_failed", ""))
    seat_failed = str(gated.get("seat_failed", ""))

    seam = _seam_outcome(gated)
    if seam is not None:
        outcome = seam
    elif seat_admitted is False:
        # The seat's output did not meet its own seat-owned contract (WP-E8;
        # ADR-046 §2). Refuse before shipping — a distinct, higher-priority gate
        # than the loop-level accept below. Only an explicit False refuses; an
        # ungated seat (None) or an admitted one falls through.
        reason = gated.get("seat_contract_reason") or "seat contract not met"
        outcome = {
            "finish": True,
            "content": f"{TERMINALS['seat_contract'].prefix}{reason}",
        }
    elif build and seat_failed:
        # Round-1 review NB-2: the seat itself is dead, so `content`,
        # `accept`/`accept_reason`, and `valid` are ALL derived from the
        # SAME terminal `_dead_seat_reason` just declared unrecognizable —
        # `_envelope_verdict` parses `diagnostics.accept` off that same
        # dead dict with no `status` check of its own. Trusting any of them
        # below this point is a wrong-accept: the reviewer's capture
        # (`{"success": false, "error": "...", "diagnostics": {"accept":
        # false, "accept_reason": "see /Users/dev/x.py"}}`) shipped
        # `Another round needed: see /Users/dev/x.py` — a path from
        # a dead terminal — when the accept branch sat above this one.
        #
        # NOT gated on `valid` (unlike seat_gate_failed below, whose
        # terminal IS trustworthy): shape zeroes `content` to "" on a dead
        # seat, and form_gate's validity check runs that empty string
        # against the destination's extension — trivially valid Python but
        # invalid JSON. Gating on `valid` here let a `.json` destination
        # fall through to the form-gate-invalid branch and blame JSON
        # syntax for a seat that never ran (Note 5).
        #
        # Still ahead of `seat_gate_failed` below: a dead seat proves there
        # is nothing to admit, which subsumes "the admission verdict is
        # unknown" (the two are independent failures in practice — a
        # crashed seat leaves the defensively-wrapped seat_contract node
        # healthy — but the seat's own death is the more certain fact).
        outcome = {
            "finish": True,
            "content": (
                f"{TERMINALS['build_refused'].prefix}serving pipeline error: "
                f"{seat_failed}; nothing was built or written"
            ),
        }
    elif build and accept is False:
        # The accept gate rejected the deliverable: route another round rather
        # than ship it, even though it parses (ODP-2, the client owns the loop;
        # ADR-048 §1). Only an explicit False rejects — an ungated turn (accept
        # None) or an accepted one falls through to the normal path.
        reason = gated.get("accept_reason") or "accept gate rejected"
        outcome = {
            "finish": True,
            "content": f"{TERMINALS['accept_gate'].prefix}{reason}",
        }
    elif build and gated.get("valid", False) and seat_gate_failed:
        # #155: the seat-side gate died on a turn that actually depends on
        # it.
        #
        # PLACEMENT, which the design doc demanded a decision on and an
        # earlier round answered silently. Two constraints:
        #
        # - After the delegation seams, because the seat contract is a
        #   vacuous echo on every non-build route (only four ensembles
        #   declare a `seat_contract:` block), so refusing there kills
        #   turns its verdict cannot affect.
        # - After the accept gate, and gated on `valid`, because BOTH of
        #   those hold a REAL verdict the system computed — "tests do not
        #   pass" with its retry invitation, and "deliverable for a.py is
        #   not valid Python: <SyntaxError>" — while this one only says
        #   the admission verdict is unknown. Refusing ahead of either
        #   replaced a specific, actionable reason with a generic one, and
        #   `_reject_kind` carries that reason into the recall templates,
        #   so a later "why didn't that ship?" got the pipeline error
        #   instead of the syntax error.
        #
        # The `valid` conjunct is what makes the next sentence true, and
        # an earlier draft asserted it without it: this fires ONLY on a
        # turn that would otherwise SHIP, on an unknown admission verdict.
        # That is the wrong-accept it exists to prevent, and nothing
        # else.
        #
        # MINTING prefix, unlike the pipeline failure above, because
        # routing succeeded by construction to reach the build branch, so
        # is_build_ask is KNOWN rather than unknowable. (An earlier draft
        # justified it as preserving a `rejected_contract` entry the system
        # already earned. That was wrong, and was lifted from the design
        # doc's Arc B bullet about a dead `seat` DISPATCH node — a
        # different fault. Measured: before this arc a dead seat_contract
        # SHIPPED, minting `shipped`. The change converts a wrong-accept
        # into a refusal, which is why the entry must still mint.)
        outcome = {
            "finish": True,
            "content": (
                f"{TERMINALS['build_refused'].prefix}serving pipeline error: "
                f"{seat_gate_failed}; nothing was built or written"
            ),
        }
    elif build and gated.get("valid", False):
        outcome = _write_outcome(gated, content)
    elif build:
        # build=True already proves this turn carried a build ask (this
        # branch is a form-gate parse failure, only ever reachable on the
        # build path) — no is_build_ask threading needed, always the
        # build-scoped prefix (review round 2 new blocker 2).
        reason = gated.get("reason", "invalid deliverable")
        outcome = {
            "finish": True,
            "content": f"{TERMINALS['build_refused'].prefix}{reason}",
        }
    elif seat_failed:
        # #174: a dead seat's placeholder must not ship as the prose finish
        # — the remaining dishonest gap #166's build-side guard does not
        # reach (a non-build turn is never a client write). Prefix by
        # `is_build_ask`, not `build`: this branch runs with `build` False
        # by construction, but the SAME dead-seat shape can answer a build
        # ask's own discovery/explain round (recap grounding, #133/#134).
        prefix = (
            TERMINALS["build_refused"].prefix
            if is_build_ask
            else TERMINALS["refused"].prefix
        )
        outcome = {
            "finish": True,
            "content": (
                f"{prefix}serving pipeline error: {seat_failed}; "
                f"nothing was built or written"
            ),
        }
    else:
        outcome = {"finish": True, "content": content}

    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
