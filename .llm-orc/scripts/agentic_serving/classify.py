#!/usr/bin/env python3
"""Serving Ensemble — classify (decider) node.

Emits the routing decision the dispatch seat resolves:

    {"target", "kind", "file", "dispatch_input", "build"}

Routing is deterministic where the signal is structural: an explain-shaped turn
is non-build prose; a turn with a build verb or a named target file is a build
routed to the default code-generation seat. The build-vs-non-build (executable-
deliverable) determination is classify's own responsibility (ADR-046 §1
responsibility matrix) — ``build`` gates marshal's file-vs-prose shaping and, at
WP-D8, the gated accept shape.

When neither structural signal resolves the turn, classify does NOT guess a
default seat: it emits ``needs_decider: true`` and leaves ``target`` empty, so a
guarded model-backed ``decide`` node reads the turn intent and a ``resolve`` node
merges the two (scenarios.md "classify reads intent with a model-backed decider
when the signal is not structural"; ADR-046 §1, classify is the decider seat).
Determinism is preserved: the model runs only on the guarded ambiguous path, its
output is a closed target set, and an unresolved target fails at dispatch.

The seat is filled by dynamic dispatch on ``${resolve.target}``, so swapping a
seat strategy is a change to this decision or the operator default, never to the
skeleton (AS-11).
"""

# /// llm-orc
# files = [
#   "_helpers.py",
#   "chain_plan.py",
#   "_commands.py",
# ]
# ///

from __future__ import annotations

import ast
import json
import keyword
import re
import sys
from pathlib import Path
from typing import NamedTuple

from _commands import read_ask as _read_ask
from _commands import test_files_to_run as _test_files_to_run
from _helpers import BUILD_RE as _BUILD_RE
from _helpers import FILE_RE as _FILE_RE
from _helpers import FIX_VERB_RE as _FIX_VERB_RE
from _helpers import PRIOR_CODE_MARKER as _PRIOR_CODE_MARKER
from _helpers import ROUTED_FILE_PREFIX as _ROUTED_FILE_PREFIX
from _helpers import TESTS_PRIMARY_RE as _TESTS_PRIMARY_RE
from _helpers import accepted_test_places as _accepted_test_places
from _helpers import child_input_value as _child_input_value
from _helpers import column_lines as _column_lines
from _helpers import dotted_module_name as _dotted_module_name
from _helpers import embed_ask as _embed_ask
from _helpers import embed_block as _embed_block
from _helpers import glob_listing_root as _glob_listing_root
from _helpers import latest_ran_block as _latest_ran_block
from _helpers import listing_is_established as _listing_is_established
from _helpers import raw_workspace_entries as _raw_workspace_entries
from _helpers import resolve_workspace_entries as _resolve_workspace_entries
from _helpers import tests_companion_file as _tests_companion_file
from chain_plan import _EXPLAIN_SEAT, _TESTS_SEAT
from chain_plan import SignalBundle as _SignalBundle
from chain_plan import advance as _advance

_EXPLAIN_MARKERS = (
    "explain",
    "what does",
    "how does",
    "describe",
    "summarize",
    "why does",
    "what is",
    "tell me",
)
# An interrogative-shaped turn asks for understanding; it outranks the
# named-file build signal ("What approach does palindrome.py use?" is an
# explain turn, not a build). The yes/no forms are deliberately narrow —
# only memory-shaped questions addressed to the assistant ("did you…",
# "have you…"); "can/could/will you write X" are polite imperatives and
# must stay on the build path (ladder turn 5 mis-route, 2026-07-09).
_INTERROGATIVE_RE = re.compile(
    r"^(?:what|why|how|when|where|which|who)\b|^(?:did|have) you\b",
    re.IGNORECASE,
)
# glob->read grounded-explain (WS-3 slice 1): the memory-shaped clause of
# _INTERROGATIVE_RE above, isolated. "did you.../have you..." are questions
# about the assistant's own past actions, not a bare-symbol code question —
# explain-discovery must never glob the workspace for one (a category
# mismatch, not an honesty gap the mechanism is meant to close).
_MEMORY_INTERROGATIVE_RE = re.compile(r"^(?:did|have) you\b", re.IGNORECASE)
# review round 1 blocker 1: the memory-interrogative sub-shape where seeing
# (receiving) the previous message is STRUCTURALLY certain — it's on the
# wire. Every other "did/have you..." turn asks about a proposition the
# ledger cannot confirm or deny wholesale ("did you delete my files?", "did
# you run the tests?"); only THIS shape earns the affirmative "Yes -" lead
# (_memory_interrogative_message). Round 2 major 1: anchored at the END too
# — the noun phrase must terminate the question (optional "?" only), so a
# trailing qualifier ("...about the auth bug?") falls to the non-affirming
# record-only template instead of affirming a claim about a DIFFERENT
# question than the one actually on the wire.
_SAW_QUERY_RE = re.compile(
    r"^(?:did|have) you (?:see|get|receive|read) my (?:previous|last) "
    r"(?:query|message|question)\??$",
    re.IGNORECASE,
)
# review round 1 blocker 3 (widened round 2, new blocker 1): a tight
# structural floor for recap questions — deliberately NOT keyed on the loose
# _MAYBE_RECALL_RE/defer_recall extension, which fires on any incidental
# ordinal word (including inside a genuine concept question like "explain
# how first-class functions work"). Anchored at BOTH ends (optional "?"
# only, round 2 major 2): "what did we build?" resolves here, but "what did
# we build this with?" — a trailing prepositional continuation asking about
# something else entirely (the tool, not the artifact) — falls through
# instead of being answered as if the object were "everything".
_RECAP_RE = re.compile(
    r"^what (?:have|'ve) (?:we|you) (?:built|made|done|written) so far\??$"
    r"|^what did (?:we|you) build\??$"
    r"|^summarize what (?:we|you)(?:'ve| have) built\??$"
    r"|^list everything (?:we|you) (?:made|created|built|wrote)\??$"
    r"|^list everything (?:we|you)(?:'ve| have) (?:made|created|built|wrote)\??$"
    r"|^recap what (?:we|you)(?:'ve| have) done\??$"
    r"|^what files have (?:we|you) (?:created|made|written)\??$"
    r"|^give me a summary of the work\??$"
    r"|^summarize the (?:work|session)\??$"
    r"|^so what do we have now\??$"
    r"|^where did we end up\??$",
    re.IGNORECASE,
)
# Review round 2 new blocker 1 (fuzzy recap unguarded) + new blocker 3 (the
# now-deleted phantom-symbol backstop was dead code): one architectural
# resolution mirroring #82's shipped two-layer pattern (_RECALL_RE tight
# floor + _MAYBE_RECALL_RE loose decider extension). A loose recap-flavored
# turn the tight floor above did not resolve — first/second person plus an
# artifact-verb flavor — defers to the guarded decider with a "recap"
# option, instead of either answering deterministically (too risky — this
# is a genuine free-text judgment call, "is this really asking me to list
# what I've built") or falling silently through to the free explainer (the
# unguarded gap new blocker 1 demonstrated).
#
# Review round 3 blocker: the pattern above was unanchored, so "you made" /
# "we built" / etc. matched ANYWHERE in a sentence — including as a MODIFIER
# clause on a build/action object ("tests for the storage module you
# wrote", "delete the file you created"). Anchored at BOTH ends now, same
# discipline as _RECAP_RE and _SAW_QUERY_RE: an interrogative-shaped OPENER
# (what/how/can/could/would/so/where), a we/you + past-tense make-verb
# core, terminating at an optional trailing "so far" then "?"/end-of-string
# — no trailing object or action clause survives. This is deliberately
# narrower than the floor's exact literal phrasings: it exists only to
# catch a recap QUESTION the floor misses by inflection or an inserted
# adverb ("what exactly have you built so far?", "can you list everything
# you've made?"), never a recap-flavored clause attached to something else.
#
# Review round 4 MAJOR: the both-ends anchor above tests the VERB's
# POSITION only — but an English relative clause ends on its verb too ("the
# helper you made", "the module you created"). A specific-artifact question
# ("can you explain the helper you made?", "where is the test file you
# created?") satisfies the same shape up through the final verb, so it
# matched too — stealing a glob->read grounding round (need-glob on
# origin/main) for a decider deferral with no glob round at all. The
# reviewer's discriminator, now binding: a recap's OBJECT is universal
# (everything/anything/all, or the what/which...so far frame) — never a
# determiner + specific noun immediately before the final make-verb. Two
# independent, both-required guards:
#
# (a) _UNIVERSAL_RECAP_RE — a universal-object token (everything/anything/
#     all) in the object position, OR the narrower what/which...so far
#     frame (the two round-2/round-3 positives: "what exactly have you
#     built so far?" has no universal token but IS the so-far frame; "can
#     you list everything you've made?" has the token but not "so far").
# (b) _SPECIFIC_ARTIFACT_RE — a VETO: a determiner (the/that/this/my/your/
#     our) + noun phrase immediately preceding "you/we + verb" marks a
#     specific-artifact relative clause, never a recap object, even when a
#     universal token happens to appear elsewhere in the same sentence.
#
# Tightened in the conservative direction: an under-matched recap question
# falls through to routing byte-identical to origin/main (a decider-judgment
# residual already accepted by round 2); an over-match steals a grounding
# round, the failure round 4 exists to close.
_UNIVERSAL_RECAP_RE = re.compile(
    r"^(?:what|how|can|could|would|so|where)\b[^.!?]*"
    r"\b(?:everything|anything|all)\b[^.!?]*"
    r"\b(?:we|you)\b[^.!?]*"
    r"\b(?:built|made|created|wrote|written|done)\b"
    r"(?: so far)?\??$"
    r"|^(?:what|which)\b[^.!?]*"
    r"\b(?:we|you)\b[^.!?]*"
    r"\b(?:built|made|created|wrote|written|done)\b"
    r"\s+so far\??$",
    re.IGNORECASE,
)
_SPECIFIC_ARTIFACT_RE = re.compile(
    r"\b(?:the|that|this|my|your|our)\b[^.!?]*?"
    r"\b(?:you|we)\s+(?:built|made|created|wrote|written|done)\b",
    re.IGNORECASE,
)


def _is_maybe_recap(task: str) -> bool:
    """The recap decider extension's loose match (review round 4): a
    universal-object recap signal present, AND no specific-artifact
    relative clause vetoing it. See the guard regexes' own comments."""
    return bool(_UNIVERSAL_RECAP_RE.search(task)) and not bool(
        _SPECIFIC_ARTIFACT_RE.search(task)
    )
# #82 deep recall: a FIRST-anchored query about the "first thing" I/you
# built ("what did the first thing I asked you to build do?"). This is an
# INTERIM structural detector, deliberately tight to avoid the review's
# false-positive hijacks ("the first argument to build()", "the first class
# created in models.py"): it requires the exact "first thing" anchor plus a
# first-person agent (I/you) bound to a build verb. The model-decider replaces
# it next (WS-2), where a loose pre-filter gates a model that classifies recall
# robustly; write-history SELECTION keeps the answer honest either way. Only
# "first" matches (the selector answers ledger[0]); last/Nth ladder later.
_RECALL_RE = re.compile(
    r"\bfirst thing\b[^?.!]*\b(?:i|you)\b[^?.!]*"
    r"\b(?:ask(?:ed)?|build|built|wrote|created?|made|implement(?:ed)?)\b"
    r"|\b(?:i|you)\b[^?.!]*"
    r"\b(?:build|built|wrote|created?|made)\b[^?.!]*\bfirst thing\b",
    re.IGNORECASE,
)
# #82 detection layer 2: a LOOSE first-ordinal pre-filter for the fuzzy
# phrasings the tight _RECALL_RE cannot safely anchor ("the earliest thing you
# built", "what did you build originally"). It only gates DEFERRAL to the
# guarded model-decider — the model discriminates genuine recall from
# incidental ordinal use ("first-class functions", "the original design"), and
# structural selection keeps the answer honest either way. First-semantic
# terms only (adversarial-review finding 3 widened the set); last/Nth are
# named-forward (the selector answers ledger[0]).
_MAYBE_RECALL_RE = re.compile(
    r"\b(?:first|1st|earliest|initial|originally|original|beginning)\b"
    r"|\bthe start\b",
    re.IGNORECASE,
)
# issue #83: a build verb that implies the named file already exists in the
# client workspace. "write"/"create" stay fresh-create — requesting a read
# for a file that does not exist yet would refuse a valid build.
_EXISTING_RE = re.compile(
    r"\b(fix|update|modify|refactor|edit|change|existing)\b", re.IGNORECASE
)
# Context-block headers (the caller's render grammar). Visible = untruncated
# wrote block or successful read block; attempted = any read header. The
# optional variant group keeps a "(truncated)"/"(over-budget)" suffix out
# of the path.
_VISIBLE_HEADER_RE = re.compile(
    r"^assistant: \[(?:wrote|read) ([^\]]+?)"
    r"( \((?:truncated|failed|oversize|over-budget)\))?\]$",
    re.MULTILINE,
)
_READ_ATTEMPT_RE = re.compile(
    r"^assistant: \[read ([^\]]+?)"
    r"( \((failed|oversize|over-budget|truncated)\))?\]",
    re.MULTILINE,
)
_READ_CAP_KB = 96
# C1 (#145; re-denominated in tokens, BLOCKER 1 review rounds 1-2): mirrors
# the caller's _READ_TOKEN_BUDGET exactly (same name, same unit — no KB
# conversion needed this time) — classify.py runs standalone with no
# cross-boundary import (the same reason _READ_CAP_KB above duplicates its
# caller's per-file cap). 35,000 (review round 2 fork resolution): the
# caller-side constant is the derivation's home (see
# serving_ensemble_caller.py's own comment); the number here exists only
# to keep the drift assert (MAJOR 2, review round 1) meaningful — the
# over-budget refusal's wording (below) speaks in plain terms and does
# not display the raw figure.
_READ_TOKEN_BUDGET = 35000
# issue #83 run half: the run phrasings live in _commands.py (the intent
# table classify and the run-command shape share). Composite turns are kept
# off the run path by verb suppression, not the phrasing window: any build or
# edit verb in the turn ("write tests ... and run them", "fix ... and rerun
# the tests") routes build-first — the follow-on run is the user's next turn
# (review finding 2026-07-09: the run route must never swallow a build).
_RAN_HEADER_RE = re.compile(r"^assistant: \[ran ", re.MULTILINE)
# issue #83 discovery: the exact rung-1 module-stem phrasings ("<stem>
# module", "module <stem>", "tests for <stem>"). The captured stem is
# identifier-ish — a strict charset subset of the run argument charset, so the glob
# pattern template downstream stays metacharacter-free (the run-command
# discipline).
_STEM_RES = (
    re.compile(r"\b([A-Za-z_]\w*)\s+modules?\b", re.IGNORECASE),
    re.compile(r"\bmodules?\s+([A-Za-z_]\w*)\b", re.IGNORECASE),
    re.compile(r"\btests?\s+for\s+(?:the\s+)?([A-Za-z_]\w*)\b", re.IGNORECASE),
)
# Anaphora, filler, and imperative verbs the phrasings can capture ("tests
# for it", "fix module storage" capturing "fix") — these stay with today's
# routing (design bounds).
_STEM_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "it",
        "them",
        "this",
        "that",
        "these",
        "those",
        "all",
        "each",
        "every",
        "some",
        "any",
        "both",
        "one",
        "same",
        "my",
        "your",
        "our",
        "his",
        "her",
        "its",
        "their",
        "me",
        "us",
        "and",
        "or",
        "in",
        "of",
        "for",
        "with",
        "to",
        "so",
        "then",
        "please",
        "now",
        "named",
        "called",
        "which",
        "whole",
        "module",
        "modules",
        "existing",
        "new",
        "test",
        "tests",
        "python",
        "write",
        "implement",
        "create",
        "build",
        "generate",
        "refactor",
        "fix",
        "add",
        "code",
        "update",
        "modify",
        "edit",
        "change",
        "run",
    }
)


def _extract_file(task: str) -> str:
    """A structural filename signal from the turn (e.g. 'in add.py')."""
    match = _FILE_RE.search(task)
    return match.group(1) if match else ""


def _named_source_files(task: str) -> list[str]:
    """Every named non-test source file, first-mention order, deduped."""
    files: list[str] = []
    for match in _FILE_RE.finditer(task):
        path = match.group(1)
        if path.rsplit("/", 1)[-1].startswith("test_"):
            continue
        if path not in files:
            files.append(path)
    return files


def _run_test_command(task: str) -> str:
    """The closed run template: ``pytest -q`` + regex-safe named test files.

    Never model text (deterministic control) — the only variable part is
    filenames already restricted to ``_FILE_RE``'s metacharacter-free
    charset, re-asserted here.
    """
    return " ".join(["pytest", "-q", *_test_files_to_run(task)]).strip()


def _attempt_reason(variant: str, visible: set[str], client: bool = True) -> str:
    """The failure detail a read-attempt variant records, shared by the
    basename-keyed ``_visibility`` and the full-path ``_visibility_paths``
    (#144) so the two namespaces can never word the same refusal
    differently. ``client=False`` (the self-read namespace) drops the
    "client" attribution — a failed SERVER-side read never involved the
    client (review finding 4)."""
    if variant == "oversize":
        return f"file exceeds the {_READ_CAP_KB} KB read cap"
    if variant == "truncated":
        # #121 live-gate discovery: the CLIENT capped the read output (a
        # bound inside the serve's own cap), so the content arrived
        # partial — refused whole-file-or-refuse, never half-grounded.
        return "the client truncated the read (file exceeds the client's read cap)"
    if variant == "failed":
        return "client read failed" if client else "read failed"
    if variant == "over-budget":
        # C1 (#145): the caller already refused to render this read's
        # body (it would have pushed the total held projected-token
        # count over budget) — name the budget and the files already
        # holding it, and state the remedy as its own plain sentence
        # (minor 5, review round 1) so the refusal is actionable, not
        # just honest. Plain terms (review round 2): "the session read
        # budget", not the raw projected-token figure — the number
        # isn't actionable to a user, only the remedy is. _READ_TOKEN_
        # BUDGET stays mirrored (drift-asserted) even though it no
        # longer appears in this string.
        if visible:
            held = ", ".join(sorted(visible))
            return (
                f"the session read budget is already held by {held}. "
                "Start a fresh session, or ask about one file at a time."
            )
        # #144 pre-flight finding 5: a lone whale — nothing else holds
        # the budget, so "held by other files" and "start a fresh
        # session" would both be false claims. The honest reason is
        # that the file's own content exceeds the budget.
        return (
            "its content alone exceeds the session read budget. "
            "The file is too large to ground an answer in one read."
        )
    return ""


def _visibility(context: str) -> tuple[set[str], dict[str, str]]:
    """(visible basenames, attempted basename -> failure detail)."""
    visible = {
        path.rsplit("/", 1)[-1]
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
        if not variant
    }
    attempted: dict[str, str] = {}
    for path, _, variant in _READ_ATTEMPT_RE.findall(context):
        reason = _attempt_reason(variant, visible)
        if reason:
            attempted[path.rsplit("/", 1)[-1]] = reason
    return visible, attempted


# issue #185 / arc 1: the ONE failure shape that means "the destination
# genuinely does not exist" — the client's own "File not found: ..." wording
# (``_render_read_block`` in the caller emits it verbatim as the trailing
# text on a "(failed)" read-attempt line). ``_attempt_reason`` above discards
# this wording (every "(failed)" variant collapses to the fixed "client read
# failed" string) because until this arc no caller needed to tell absence
# apart from any other read failure — a fix-verb ask already KNEW the file
# existed, so a failed read was always refused. A listing-driven read can
# legitimately come back absent (a truncated listing's "unknown" resolves to
# "not there after all"), and that must fall through to greenfield rather
# than refuse — see ``_files_to_request``.
_READ_FAILED_LINE_RE = re.compile(
    r"^assistant: \[read ([^\]]+?) \(failed\)\](?:[ \t]+(.*))?$", re.MULTILINE
)


def _read_reports_absent(context: str, basename: str) -> bool:
    """True when the LATEST failed-read attempt for ``basename`` reports the
    file as ABSENT (the client's "File not found" wording) rather than some
    other failure (a permissions error, a malformed response, an empty read)
    — the two are indistinguishable through ``_attempt_reason``'s generic
    "client read failed" string, so this reads the raw trailing text
    directly, same header the read-attempt scan (``_READ_ATTEMPT_RE``)
    already trusts."""
    reason = ""
    for path, trailing in _READ_FAILED_LINE_RE.findall(context):
        if path.rsplit("/", 1)[-1] == basename:
            reason = trailing
    return reason.strip().lower().startswith("file not found")


def _visible_target_body(context: str, basename: str) -> str:
    """The LATEST visible ``[wrote <path>]``/``[read <path>]`` block's body
    for ``basename`` (grounded-explain design, docs/plans/2026-07-12-
    grounded-explain-design.md): the real material a grounded explain
    dispatch quotes. Fenced block grammar — the header lives at column 0
    and the body is two-space indented (the same shape ``latest_ran_block``
    reads), so a forged header inside another block's indented body can
    never be selected; "last wins" mirrors ``_globbed_candidates``.
    """
    lines = _column_lines(context)
    start = -1
    for index, line in enumerate(lines):
        match = _VISIBLE_HEADER_RE.match(line)
        if (
            match
            and not match.group(2)
            and match.group(1).rsplit("/", 1)[-1] == basename
        ):
            start = index
    if start < 0:
        return ""
    body_lines: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("  "):
            body_lines.append(line[2:])
        elif not line.strip():
            body_lines.append("")
        else:
            break
    return "\n".join(body_lines).strip()


def _entry_paths(entry: dict) -> list[str]:
    """Every path a shipped ledger entry holds: ``paths`` when the ask wrote
    several files (#123), else its one ``path``."""
    paths = entry.get("paths")
    if isinstance(paths, list) and paths:
        return [str(path) for path in paths]
    return [str(entry["path"])]


def _ledger_recap(turn: dict) -> str:
    """The deterministic ledger recap: shipped paths plus a not-shipped
    count. Used both as the recap-floor's own answer (review round 1
    blocker 3, "what have we built so far?") and as the phantom-symbol
    backstop's fail-closed fallback (#133/#134 §4) — never more than the
    ledger holds, the same no-claims-beyond-ledger rule as
    ``_recall_message``. The count combines every non-shipped kind
    (rejected_contract/rejected_gate/refused, review round 1 blocker 2)
    rather than naming a gate for each — an aggregate tally has no
    gate-specific claim to get wrong.
    """
    ledger = turn.get("recall_ledger") or []
    valid = [entry for entry in ledger if isinstance(entry, dict)]
    shipped = [
        path
        for entry in valid
        if entry.get("outcome", "shipped") == "shipped" and entry.get("path")
        for path in _entry_paths(entry)
    ]
    not_shipped = sum(
        1 for entry in valid if entry.get("outcome", "shipped") != "shipped"
    )
    if not shipped and not not_shipped:
        return "Nothing has been built in this session yet."
    sentences = []
    if shipped:
        listed = ", ".join(f"`{path}`" for path in shipped)
        sentences.append(f"Shipped so far: {listed}.")
    if not_shipped:
        plural = "s" if not_shipped != 1 else ""
        sentences.append(f"{not_shipped} build{plural} did not ship.")
    return " ".join(sentences)


def _files_to_request(
    task: str,
    context: str,
    tests_primary: bool,
    has_build_signal: bool,
    glob_file: str = "",
) -> tuple[list[str], str]:
    """(paths to request, refusal reason) — at most one is non-empty.

    Deterministic one-round control (issue #83): a named source file that is
    neither conversation-written nor client-read triggers ONE read request;
    a file whose read was already attempted and still is not visible refuses.
    ``glob_file`` is the discovery match feeding the same seam — an unnamed-
    file discovering turn names no source file itself, so it is the only
    entry there. A glob match is existing BY CONSTRUCTION (issue #182 slice
    D: it was just found in the workspace listing), so it counts toward
    ``wants_existing`` even when the ask itself carries no fix/update-style
    verb — the matched file must still be read before the seat generates
    code, exactly as if the user had named it.

    Issue #185 / arc 1: ``glob_file`` may now ALSO be a NAMED destination
    the ask already spelled out, confirmed existing by
    ``_named_build_discovery`` — in that case it duplicates an entry
    ``_named_source_files`` already found, so it is de-duplicated on the
    way in rather than requested twice. And a read the LISTING drove (never
    a fix-verb ask, which needed no listing) that comes back reporting the
    file genuinely ABSENT is not a refusal: the workspace has already had
    its say, so the build falls through to greenfield instead of refusing a
    file that turns out not to exist.
    """
    wants_existing = (
        tests_primary
        or (has_build_signal and bool(_EXISTING_RE.search(task)))
        or bool(glob_file)
    )
    if not wants_existing:
        return [], ""
    named = _named_source_files(task)
    if glob_file:
        named = [glob_file, *(path for path in named if path != glob_file)]
    visible, attempted = _visibility(context)
    to_request: list[str] = []
    for path in named:
        basename = path.rsplit("/", 1)[-1]
        if basename in visible:
            continue
        if basename in attempted:
            if (
                glob_file
                and path == glob_file
                and _read_reports_absent(context, basename)
            ):
                # arc 1, invariant 5: a listing-driven read that confirms
                # absence is the greenfield signal, never a refusal.
                continue
            return [], f"could not read {path}: {attempted[basename]}"
        to_request.append(path)
    return to_request, ""


# Rung 1.5, convergent-fix design (docs/plans/2026-07-12-convergent-fix-
# design.md): a closed template, never model text — the stem is charset-
# checked before it may enter the "test_<stem>.py" read request.
_TARGET_STEM_RE = re.compile(r"^[A-Za-z_]\w*$")


def _target_test_file(
    task: str,
    named_basename: str,
    context: str,
    tests_primary: bool,
    read_paths: list[str] | None = None,
    target: str = "",
) -> str:
    """The ``test_<stem>.py`` to read once before a gated edit (rung 1.5):
    reuses the need-files read seam, skips (never refuses) when absent or
    already attempted — unlike a named source file, a missing test costs
    nothing but today's behavior. A fix-led turn falls back to the bare
    name; any other edit reads only the path a complete listing shows.

    When a complete listing shows exactly one ``test_<stem>.py`` in a place
    the existing-tests rule accepts (``_listed_test_file``), that listed path
    is the one read (#182); the bare name is the fallback.

    The file is the spec when it has a failing test (#182), so a view from an
    EARLIER turn is not enough: the user may have edited the file since. It is
    read again unless this turn already read it (``read_paths``; ``None``
    means the caller cannot tell, which keeps the old rule).
    """
    if tests_primary:
        return ""
    if not named_basename.endswith(".py") or named_basename.startswith("test_"):
        return ""
    stem = named_basename[: -len(".py")]
    if not _TARGET_STEM_RE.match(stem):
        return ""
    test_name = f"test_{stem}.py"
    listed = _listed_test_file(context, target)
    if not _FIX_VERB_RE.match(task):
        # any other edit: only a test file a complete listing shows (the
        # gate runs it against the candidate), never the bare-name guess
        return _listed_test_read(context, listed, read_paths) if listed else ""
    if listed and listed != test_name:
        return _listed_test_read(context, listed, read_paths)
    visible, attempted = _visibility(context)
    if test_name in attempted:
        return ""
    if test_name in visible and (
        read_paths is None
        or any(path.rsplit("/", 1)[-1] == test_name for path in read_paths)
    ):
        return ""
    return test_name


def _listed_test_file(context: str, target: str) -> str:
    """The one ``test_<stem>.py`` a complete listing shows in an accepted
    place for ``target`` (the same places the existing-tests rule takes),
    spelled relative to the listing's root; ``""`` when there is no usable
    complete listing, the listing does not show the target, or the places
    hold none or several (the caller then reads the bare name)."""
    listing = _latest_glob_listing(context)
    if not target or listing is None or listing.truncated:
        return ""
    if _listing_is_unusable(context):
        return ""
    root = _companion_root(context)
    shown = {_listing_relative(path, root) for path in listing.paths}
    wanted = _listing_relative(target, root)
    if wanted not in shown:
        return ""
    matches = sorted(shown & _accepted_test_places(wanted))
    return matches[0] if len(matches) == 1 else ""


def _listed_test_read(context: str, listed: str, read_paths: list[str] | None) -> str:
    """``listed`` when it is still to be read: not attempted and failed, cut
    or over budget earlier, and not read this turn (``read_paths``; ``None``
    keeps the old rule, a view alone). Keyed on the path itself, so a failed
    read of the bare name does not stand in for it."""
    root = _companion_root(context)
    if any(
        variant and _is_that_path(path, listed, root)
        for path, _, variant in _READ_ATTEMPT_RE.findall(context)
    ):
        return ""
    viewed = any(
        not variant and _is_that_path(path, listed, root)
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
    )
    if viewed and (
        read_paths is None
        or any(_is_that_path(path, listed, root) for path in read_paths)
    ):
        return ""
    return listed


# glob->read grounded-explain (WS-3 slice 1, docs/plans/2026-07-14-glob-
# read-grounded-explain-design.md): general English function words only —
# NOT code terms (docs/plans/2026-07-14-grep-read-spikes/spike1-bare-
# mentions.py, the ``STOP`` set, reused verbatim). Deliberately excludes
# code-flavored words so the extractor cannot be hand-tuned to a passing
# gate; a bare-symbol turn's real code tokens (module/function names, and
# ordinary English content words like "decorator") always survive.
_EXPLAIN_STOPWORDS = frozenset(
    {
        "how",
        "what",
        "where",
        "when",
        "why",
        "which",
        "who",
        "whose",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "done",
        "doing",
        "has",
        "have",
        "had",
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "we",
        "you",
        "i",
        "my",
        "your",
        "our",
        "of",
        "to",
        "in",
        "on",
        "for",
        "from",
        "with",
        "by",
        "at",
        "as",
        "into",
        "about",
        "over",
        "under",
        "between",
        "through",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "so",
        "because",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "get",
        "gets",
        "got",
        "make",
        "makes",
        "made",
        "use",
        "uses",
        "used",
        "using",
        "there",
        "here",
        "not",
        "no",
        "yes",
        "any",
        "all",
        "some",
        "each",
    }
)
_EXPLAIN_TOKEN_RE = re.compile(r"[a-z_][a-z0-9_]*")
_EXPLAIN_STEM_MIN_LEN = 3
# classify's OWN single-word explain markers (the rest of _EXPLAIN_MARKERS is
# either a multi-word phrase whose head word the general stopword set above
# already covers, or an auxiliary already in it) are routing vocabulary, not
# content — excluding them from stem candidacy mirrors _STEM_STOPWORDS's
# existing exclusion of build-verb markers from module-stem extraction. Kept
# separate from _EXPLAIN_STOPWORDS so that set stays a verbatim copy of the
# spike's STOP.
_EXPLAIN_MARKER_WORDS = frozenset({"explain", "describe", "summarize"})


def _explain_stems(task: str) -> list[str]:
    """Candidate glob stems for a bare-symbol explain turn (glob->read
    grounded-explain, WS-3 slice 1): every identifier-shaped token, len >=
    3, minus the general-English stopword set above and classify's own
    explain-marker words, first-mention order, deduped. Tokens are
    charset-checked by construction (the token regex itself), so the result
    is safe to comma-join into a glob pattern template downstream (the
    run-command discipline)."""
    seen: set[str] = set()
    stems: list[str] = []
    for match in _EXPLAIN_TOKEN_RE.finditer(task.lower()):
        token = match.group(0)
        if (
            len(token) >= _EXPLAIN_STEM_MIN_LEN
            and token not in _EXPLAIN_STOPWORDS
            and token not in _EXPLAIN_MARKER_WORDS
            and token not in seen
        ):
            seen.add(token)
            stems.append(token)
    return stems


def _module_stem(task: str) -> str:
    """The turn's single module stem, or "" (no stem, or multi-stem).

    Exact rung-1 phrasings only (discovery design 2026-07-10). Multi-stem
    turns are out of scope — they fall back to today's routing rather than
    guessing which stem the user meant.
    """
    stems: list[str] = []
    for pattern in _STEM_RES:
        for match in pattern.finditer(task):
            stem = match.group(1).lower()
            if stem not in _STEM_STOPWORDS and stem not in stems:
                stems.append(stem)
    return stems[0] if len(stems) == 1 else ""


# Mirrors serving_ensemble_caller._GLOB_MAX_PATHS (issue #148) — classify.py
# runs as a standalone script with no import across the src/.llm-orc
# boundary (the same reason _READ_CAP_KB above duplicates its caller's read
# cap), so the number is repeated here for the truncation refusal's
# wording. The M1 render-through tests catch drift between the two.
_GLOB_MAX_PATHS = 50


class _GlobListing(NamedTuple):
    """The turn's latest ``[globbed ...]`` block (issue #148 M3): its raw
    path lines, plus whether the caller's ``_GLOB_MAX_PATHS`` cap cut it.
    A grounding decision is only made over the COMPLETE candidate set, so
    ``truncated`` is a third state distinct from "no listing yet" (which
    ``_latest_glob_listing`` signals with ``None``, not this type) and
    "complete, no match" (``truncated=False`` with ``paths`` empty or non-
    matching). Collapsing truncated into either of those was the bug: into
    "no match" it produced a confidently false "no file matching" claim the
    wire itself contradicts (BLOCKER 1); into a bare ``[]`` with no signal
    at all it killed the visible-file fallback for a turn where a PRIOR
    read already grounds the file even though this round's listing is
    unusable (M3)."""

    paths: list[str]
    truncated: bool


def _latest_glob_listing(context: str) -> _GlobListing | None:
    """The turn's LATEST ``[globbed ...]`` block, or ``None`` when no
    listing exists yet (pass 1 fires). Column-0 anchored header scan
    (fenced block grammar) — an indented lookalike inside a read or run
    body never counts as a listing. Shared by ``_globbed_candidates`` (the
    single-stem build seam) and ``_explain_glob_candidates`` (the
    multi-stem explain-discovery seam, glob->read grounded-explain design).

    A ``(truncated)`` header (issue #148) means the caller's
    ``_GLOB_MAX_PATHS`` cap cut the listing — real stem families bust it,
    and the underlying glob order is mtime-based, so which paths survive is
    nondeterministic. The paths are still returned (a caller may want them
    for diagnostics), but ``truncated=True`` tells every caller a grounding
    decision must not be made over them — see ``_GlobListing``.
    """
    lines = _column_lines(context)
    start = -1
    for index, line in enumerate(lines):
        if line.startswith("assistant: [globbed "):
            start = index
    if start < 0:
        return None
    truncated = lines[start].endswith(" (truncated)]")
    paths: list[str] = []
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        paths.append(line.strip())
    return _GlobListing(paths=paths, truncated=truncated)


def _globbed_candidates(context: str, stem: str) -> tuple[list[str], bool] | None:
    """(candidates, truncated) from the turn's ``[globbed ...]`` block, or
    ``None`` when no listing exists yet (pass 1 fires).

    Matching is deterministic on the rendered block only (design bounds):
    basename contains the stem, ``.py``, not ``test_*``-named. A truncated
    listing (issue #148 M3) never contributes a candidate — the listing is
    not the complete candidate set, so matching against it could ground on
    a coin-flip subset; ``truncated=True`` lets ``_discovery`` fall back to
    visibility instead of silently treating this as "complete, zero
    matches".
    """
    listing = _latest_glob_listing(context)
    if listing is None:
        return None
    if listing.truncated:
        return [], True
    candidates: list[str] = []
    for path in listing.paths:
        basename = path.rsplit("/", 1)[-1]
        if (
            stem in basename.lower()
            and basename.endswith(".py")
            and not basename.startswith("test_")
        ):
            candidates.append(path)
    return candidates, False


def _basename_components(basename: str) -> set[str]:
    """Significant word-components of a ``.py`` candidate's basename-stem
    (len >= 3, non-digit, split on non-alphanumerics) — the named-after-the-
    symbol subset rule's component set, shared by the workspace listing rule
    (``_explain_glob_candidates``) and the serve-owned rule (#144)."""
    name = basename[: -len(".py")].lower()
    return {
        component
        for component in re.split(r"[^a-z0-9]+", name)
        if len(component) >= 3 and not component.isdigit()
    }


def _explain_glob_candidates(context: str, stems: list[str]) -> list[str] | None:
    """Candidate paths from the turn's ``[globbed ...]`` block whose basename
    is NAMED-AFTER-the-symbol by the question, or ``None`` when no listing
    exists yet — the multi-stem sibling of ``_globbed_candidates`` (glob->read
    grounded-explain, WS-3 slice 1). Shares the listing scan
    (``_latest_glob_listing``) and candidate discipline (``.py``, not
    ``test_*``).

    A file matches only when the question names EVERY significant word-
    component of its basename-stem — the component set (words len >= 3, non-
    digit, split on non-alphanumerics) is a subset of the question stems.
    Substring-union was the blocker (adversarial review): a broad stopword-
    surviving word like "context" is a substring of ``project_context.py``,
    so "how does context management work?" grounded a confident answer on an
    unrelated file. The subset rule is the design's promised "named-after-the-
    symbol" bound: ``classify.py`` ({classify}) and ``accept_gate.py``
    ({accept, gate}) still match when fully named; ``project_context.py``
    ({project, context}) does not, because "project" is not named.

    A truncated listing (issue #148 M3) never contributes a candidate,
    exactly like ``_globbed_candidates`` — ``_explain_discover``'s existing
    zero-candidate fall-through (answer conceptually, never a false refusal
    claim) already covers this case correctly, so truncation collapses into
    it rather than needing its own branch here.
    """
    listing = _latest_glob_listing(context)
    if listing is None:
        return None
    if listing.truncated:
        return []
    stem_set = set(stems)
    candidates: list[str] = []
    for path in listing.paths:
        basename = path.rsplit("/", 1)[-1]
        if not basename.endswith(".py") or basename.startswith("test_"):
            continue
        components = _basename_components(basename)
        if components and components <= stem_set:
            candidates.append(path)
    return candidates


def _explain_read_request(path: str, context: str) -> tuple[list[str], str]:
    """(paths to request, refusal reason) for the explain-discovery matched
    candidate (glob->read grounded-explain, WS-3 slice 1) — the same
    visibility/attempted discipline as ``_files_to_request``, without its
    build-only ``wants_existing`` gate: a discovery match is always wanted.
    Visible -> nothing to request; a prior failed attempt refuses instead of
    re-requesting; otherwise ONE read request.
    """
    basename = path.rsplit("/", 1)[-1]
    visible, attempted = _visibility(context)
    if basename in visible:
        return [], ""
    if basename in attempted:
        return [], f"could not read {path}: {attempted[basename]}"
    return [path], ""


# --- #144 serve-native dot-dir self-reference -----------------------------
# The serve's own scripts (THIS file's siblings) are workspace-invisible to
# the client's glob (dot-dirs, verified 2026-07-14), so self-referential
# explains discover them by direct enumeration and read them server-side.
# Opt-in per project (`serving.self_reference`, threaded by the caller as
# the turn field ``self_reference``, default off): the scripts carry
# generic basenames (shape.py, resolve.py, emit.py), and with the union
# always on, "how does shape affect the output?" in an unrelated served
# project would ground the serve's own seat-prompt builder (pre-flight
# finding 1). The flag's documented bound: self-reference assumes the
# serve-owned scripts ARE the workspace's own `.llm-orc` (the self-hosting
# deployment), so a basename shared across the two namespaces names the
# same file.


def _self_script_dir() -> Path:
    """The operative serve-owned scripts dir: THIS running script's own
    directory (fixtures copytree the scripts, so ``__file__``-relative is
    the correct enumeration there too)."""
    return Path(__file__).resolve().parent


def _self_label(path: Path) -> str:
    """The honest, client-actionable label for a serve-owned script:
    ``.llm-orc``-rooted when the deployment carries that component
    (``.llm-orc/scripts/agentic_serving/x.py``), else rooted at the scripts
    tree (``scripts/agentic_serving/x.py``, the fixture layout)."""
    parts = path.parts
    if ".llm-orc" in parts:
        index = len(parts) - 1 - parts[::-1].index(".llm-orc")
        return "/".join(parts[index:])
    return "/".join(parts[-3:])


def _self_labels() -> list[str]:
    """Labels of every enumerable serve-owned script, sorted for
    determinism — the same candidate discipline as the workspace listing
    (``.py``, never ``test_*``)."""
    return sorted(
        _self_label(path)
        for path in _self_script_dir().glob("*.py")
        if not path.name.startswith("test_")
    )


def _self_candidates(stems: list[str]) -> list[str]:
    """Serve-owned candidates for a bare-symbol explain turn: the
    byte-identical named-after-the-symbol subset rule the workspace listing
    uses (``_explain_glob_candidates``), applied to the serve's own script
    enumeration. Spike-validated 2026-08-13 (6/12 battery questions
    exactly-one, 0 wrong-file; docs/plans/2026-08-13-serve-owned-discovery-
    findings.md)."""
    stem_set = set(stems)
    candidates: list[str] = []
    for label in _self_labels():
        components = _basename_components(label.rsplit("/", 1)[-1])
        if components and components <= stem_set:
            candidates.append(label)
    return candidates


def _self_named_label(named_file: str) -> str:
    """The canonical serve-owned label a named-file explain refers to, or
    ``""`` when the name is not an exact serve-owned path. Accepts the
    dot-stripped capture too: ``_FILE_RE``'s word-boundary start drops the
    leading dot from ``.llm-orc/...``, so the user's exact naming arrives
    as ``llm-orc/...``. Exact labels only — a bare basename stays on
    today's path (a workspace twin could be meant), which keeps the
    wrong-namespace bound closed."""
    for label in _self_labels():
        if named_file == label or f".{named_file}" == label:
            return label
    return ""


def _visibility_paths(context: str) -> tuple[set[str], dict[str, str]]:
    """(visible full paths, attempted full path -> failure detail) — the
    full-path sibling of ``_visibility`` for the self-read namespace
    (pre-flight finding 2): serve-owned script paths share basenames with
    plausible workspace files, so self-read decisions key on the exact
    rendered path, never the basename. Reasons come from the same
    ``_attempt_reason`` composition, so the two namespaces can never word
    the same refusal differently."""
    visible_basenames = {
        path.rsplit("/", 1)[-1]
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
        if not variant
    }
    visible = {
        path
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
        if not variant
    }
    attempted: dict[str, str] = {}
    for path, _, variant in _READ_ATTEMPT_RE.findall(context):
        reason = _attempt_reason(variant, visible_basenames, client=False)
        if reason:
            attempted[path] = reason
    return visible, attempted


def _visible_path_body(context: str, path: str) -> str:
    """The LATEST visible block body for the EXACT rendered ``path`` — the
    full-path sibling of ``_visible_target_body`` for self-read grounding
    (pre-flight finding 2): a later workspace basename twin must never win
    the last-wins scan and get quoted under the serve-owned header."""
    lines = _column_lines(context)
    start = -1
    for index, line in enumerate(lines):
        match = _VISIBLE_HEADER_RE.match(line)
        if match and not match.group(2) and match.group(1) == path:
            start = index
    if start < 0:
        return ""
    body_lines: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("  "):
            body_lines.append(line[2:])
        elif not line.strip():
            body_lines.append("")
        else:
            break
    return "\n".join(body_lines).strip()


# --- #121 content-grep rung ------------------------------------------------
# Design: docs/plans/2026-08-13-content-grep-design.md. Fires only on the
# conceptual fall-through residue (explain, complete glob listing, zero
# union candidates): one def-anchored grep round, a deterministic
# identifier menu from the rendered block, a guarded closed-menu pick,
# and AST-confirmed grounding — the answer's file must ACTUALLY define
# every attributed identifier.

_GREP_HEADER_PREFIX = "assistant: [grepped "
_GREP_ROW_LINE_RE = re.compile(r"^  (\S+): Line (\d+): (.*)$")
_MENU_DEF_RE = re.compile(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_MENU_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=")
# The abstain sentinel the pick node uses; an identifier literally named
# this is excluded from menus at build time (design resolution 4).
_PICK_ABSTAIN = "none"
# The fixed truncation hedge (design resolution 3, final-review change
# 4): composed here deterministically, never left to seat discretion.
_GREP_HEDGE = (
    "Note: the definition search was cut before completing; other "
    "definitions may exist elsewhere in the workspace."
)


class _GrepBlock(NamedTuple):
    """The turn's latest ``[grepped ...]`` block: its stems, whether the
    result was cut (wire signals or render caps — one flag, the render
    already folded them), whether it failed, and the rendered rows."""

    stems: str
    truncated: bool
    failed: bool
    rows: list[tuple[str, int, str]]


def _latest_grep_block(context: str) -> _GrepBlock | None:
    """The turn's LATEST ``[grepped ...]`` block, or ``None`` when no grep
    round has run yet. Column-0 anchored header scan (fenced block
    grammar), last wins — mirrors ``_latest_glob_listing``."""
    lines = _column_lines(context)
    start = -1
    for index, line in enumerate(lines):
        if line.startswith(_GREP_HEADER_PREFIX):
            start = index
    if start < 0:
        return None
    header = lines[start]
    failed = " (failed)]" in header
    truncated = header.endswith(" (truncated)]")
    stems_end = header.find(" (", len(_GREP_HEADER_PREFIX))
    if stems_end < 0:
        stems_end = header.find("]", len(_GREP_HEADER_PREFIX))
    stems = header[len(_GREP_HEADER_PREFIX) : stems_end]
    rows: list[tuple[str, int, str]] = []
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        row = _GREP_ROW_LINE_RE.match(line)
        if row:
            rows.append((row.group(1), int(row.group(2)), row.group(3)))
    return _GrepBlock(stems=stems, truncated=truncated, failed=failed, rows=rows)


def _grep_surface_ok(path: str, self_reference: bool) -> bool:
    """The deterministic search surface (design resolution 6): non-test,
    non-docs ``.py``; any hidden path component excludes — except the
    exact #144 self-read label shape
    ``.llm-orc/scripts/agentic_serving/<basename>.py``, admitted iff the
    self-reference flag is on, so the flag-on surface and the native
    read seam admit the same set."""
    if path.startswith("/") or "\\" in path:
        # absolute or backslash rows are outside the deterministic
        # relativized surface (review round 1 finding 8)
        return False
    parts = path.split("/")
    name = parts[-1]
    if not name.endswith(".py") or name.startswith("test_"):
        return False
    if name.startswith("."):
        return False
    if parts[0] == "docs":
        return False
    if any(part.startswith(".") for part in parts[:-1]):
        return (
            self_reference
            and len(parts) == 4
            and parts[0] == ".llm-orc"
            and parts[1] == "scripts"
            and parts[2] == "agentic_serving"
        )
    return True


def _grep_menu(
    rows: list[tuple[str, int, str]], stems: list[str], self_reference: bool
) -> dict[str, str]:
    """identifier -> definition-site file, from the rendered rows alone:
    def-line shapes only (a mention never enters), identifier CONTAINS a
    question stem (case-insensitive, the wire pattern's semantics), and
    exactly ONE def-site file per identifier. First-occurrence order."""
    lowered = [stem.lower() for stem in stems]
    def_sites: dict[str, set[str]] = {}
    order: list[str] = []
    for path, _lineno, text in rows:
        if not _grep_surface_ok(path, self_reference):
            continue
        match = _MENU_DEF_RE.match(text) or _MENU_ASSIGN_RE.match(text)
        if not match:
            continue
        identifier = match.group(1)
        if identifier == _PICK_ABSTAIN:
            continue
        low = identifier.lower()
        if not any(stem in low for stem in lowered):
            continue
        if identifier not in def_sites:
            order.append(identifier)
        def_sites.setdefault(identifier, set()).add(path)
    return {
        identifier: next(iter(def_sites[identifier]))
        for identifier in order
        if len(def_sites[identifier]) == 1
    }


def _ast_defined_names(source: str) -> set[str] | None:
    """Every name the source ACTUALLY defines (functions, classes at any
    depth; module-level Assign and AnnAssign targets), or ``None`` when
    the source does not parse. A docstring or string literal containing
    ``def foo`` is not an AST definition — the forged-def-line guard
    (design resolution 5)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


class _GrepPhase(NamedTuple):
    """The grep rung's contribution to the turn, all-empty when inert."""

    needs_grep: str = ""
    defer_pick: bool = False
    pick_input: str = ""
    pick_menu: dict[str, str] = {}
    grounded_file: str = ""
    grounded_names: list[str] = []
    hedge: bool = False
    read_failed: str = ""
    not_grounded_reason: str = ""


def _read_variant(context: str, path: str) -> str | None:
    """The rendered variant of ``path``'s LAST ``[read ...]`` header ("" =
    whole body visible), or ``None`` when no block for that exact path
    exists. Full-path keyed."""
    variant: str | None = None
    for match in _READ_ATTEMPT_RE.finditer(context):
        if match.group(1) == path:
            variant = match.group(3) or ""
    return variant


def _empty_glob_listing(context: str) -> bool:
    """True when the turn's LATEST glob block is the render's exact
    zero-match form — complete knowledge (nothing matched), not a client
    error, so the grep round may fire (review round 1 finding 3)."""
    last = ""
    for line in _column_lines(context):
        if line.startswith("assistant: [globbed "):
            last = line
    return last.endswith("(failed)] empty glob result")


def _grep_phase(
    context: str,
    task: str,
    stems: list[str],
    self_reference: bool,
    turn_reads: list[str],
) -> _GrepPhase:
    """The #121 state machine over the rendered context: no grep block +
    complete (or complete-but-empty) listing -> one grep round; block
    failed/empty menu -> conceptual fall-through; no THIS-TURN read of a
    menu file -> defer the pick; this-turn read visible -> AST-confirmed
    grounding; this-turn read failed -> honest refusal.

    Grounding keys on ``turn_reads`` — the caller's STRUCTURAL record of
    this turn's read tool_calls and native self reads (review round 2
    blocker N1: rendered-text order is first-occurrence with in-place
    updates, so "the last rendered header" is not the latest read, and
    keying on it livelocked the pick; a stale prior-turn read is never a
    this-turn read, so it can neither bypass the pick nor preempt a
    grounding with its old failure)."""
    block = _latest_grep_block(context)
    if block is None:
        listing = _latest_glob_listing(context)
        complete = (
            listing is not None and not listing.truncated and bool(listing.paths)
        ) or _empty_glob_listing(context)
        if complete:
            return _GrepPhase(needs_grep=",".join(stems))
        return _GrepPhase()
    if block.failed:
        return _GrepPhase()
    menu = _grep_menu(block.rows, stems, self_reference)
    if not menu:
        return _GrepPhase()
    for path in turn_reads:
        if path not in menu.values():
            continue
        variant = _read_variant(context, path)
        if variant is None:
            continue
        if not variant:
            body = _visible_path_body(context, path)
            names = _ast_defined_names(body) if body else None
            confirmed = [
                identifier
                for identifier, def_file in menu.items()
                if def_file == path and names is not None and identifier in names
            ]
            if confirmed:
                return _GrepPhase(
                    grounded_file=path,
                    grounded_names=confirmed,
                    hedge=block.truncated,
                )
            attributed = [i for i, f in menu.items() if f == path]
            return _GrepPhase(
                grounded_file=path,
                not_grounded_reason=(
                    f"the read content of {path} does not define "
                    f"{', '.join(attributed)}"
                ),
            )
        # Round-2 N2: a native self read never involved the client.
        reason = _attempt_reason(
            variant,
            _visibility(context)[0],
            client=not path.startswith(".llm-orc/"),
        )
        return _GrepPhase(read_failed=f"could not read {path}: {reason}")
    lines = [f"- {identifier} ({menu[identifier]})" for identifier in menu]
    pick_input = (
        f"Question: {task}\n\n"
        "Identifiers (REAL definitions found in this workspace):\n"
        + "\n".join(lines)
        + "\n\nPick the ONE identifier whose definition most directly "
        "answers the question, or abstain.\nRespond with ONLY a JSON "
        'object, no other text: {"pick": "<identifier-from-the-list>"} '
        'or {"pick": "none"}'
    )
    return _GrepPhase(defer_pick=True, pick_input=pick_input, pick_menu=menu)


def _self_read_request(label: str, context: str) -> tuple[list[str], str]:
    """(self paths to read, refusal reason) for a serve-owned candidate —
    the full-path-keyed sibling of ``_explain_read_request``. Visible ->
    nothing to request; a prior failed/over-budget attempt refuses instead
    of re-requesting; otherwise ONE server-side read."""
    visible, attempted = _visibility_paths(context)
    if label in visible:
        return [], ""
    if label in attempted:
        return [], f"could not read {label}: {attempted[label]}"
    return [label], ""


def _explain_discover(
    context: str, stems: list[str], self_reference: bool = False
) -> tuple[str, str, str, str, list[str], str, list[str]]:
    """(named_file, named_basename, needs_glob, glob_failed, needs_files,
    read_failed, needs_self_files) for a bare-symbol explain turn
    (glob->read grounded-explain, WS-3 slice 1; #144 self-reference): one
    glob round (comma-joined stems, brace-alternation pattern), then the
    shared candidate discipline (``.py``, not ``test_*``, one-or-refuse)
    over the UNION of the listing's candidates and — flag on — the serve's
    own scripts. Mirrors the build discover -> read seam's two-pass shape
    without touching it — never several files read, never a guess.

    Union timing (pre-flight finding 3): the glob round always runs first
    (a serve-owned match must never suppress the workspace half or the
    collision refusal), and serve-owned candidates join only over a
    COMPLETE listing — a truncated or failed block is not the complete
    candidate set, so the turn keeps today's conceptual fall-through
    instead of grounding over partial knowledge (the #148 semantics).
    """
    candidates = _explain_glob_candidates(context, stems)
    if candidates is None:
        return "", "", ",".join(stems), "", [], "", []
    listing = _latest_glob_listing(context)
    complete = (
        listing is not None and not listing.truncated and bool(listing.paths)
    )
    self_candidates = (
        _self_candidates(stems) if (self_reference and complete) else []
    )
    # Dedup (review finding 5): a client that CAN list dot-dirs would list
    # the self label itself — the same file must never manufacture a
    # two-candidate false-ambiguity refusal naming it twice.
    union = list(dict.fromkeys([*candidates, *self_candidates]))
    stem_list = ",".join(stems)
    if len(union) == 1:
        if self_candidates:
            label = self_candidates[0]
            needs_self, read_failed = _self_read_request(label, context)
            if not needs_self and not read_failed:
                # visible (this turn's server-side read landed) -> grounded
                return label, label.rsplit("/", 1)[-1], "", "", [], "", []
            return "", "", "", "", [], read_failed, needs_self
        candidate = union[0]
        needs_files, read_failed = _explain_read_request(candidate, context)
        basename = candidate.rsplit("/", 1)[-1]
        return candidate, basename, "", "", needs_files, read_failed, []
    if not union:
        # No repo file matched the stems — fall through to the conceptual
        # explainer (general-knowledge answer, today's behavior) rather than
        # refusing: the slice only ADDS grounding, it never removes the
        # general-answer capability. Loop-safe — the [globbed] listing
        # already exists in context, so _explain_glob_candidates returns []
        # (not None), and these all-empty signals never re-set needs_glob.
        return "", "", "", "", [], "", []
    if self_candidates:
        # A serve-owned candidate is in the mix: the refusal names where
        # each half lives (pre-flight finding 9 — "workspace listing" would
        # be a false claim for the serve's own scripts).
        parts = []
        if candidates:
            parts.append(f"{', '.join(candidates)} (workspace)")
        parts.append(f"{', '.join(self_candidates)} (the serve's own scripts)")
        refusal = (
            f"multiple files match '{stem_list}': {'; '.join(parts)}"
            " — please name one"
        )
        return "", "", "", refusal, [], "", []
    listed = ", ".join(candidates)
    refusal = (
        f"multiple files match '{stem_list}' in the workspace listing: {listed}"
        " — please name one"
    )
    return "", "", "", refusal, [], "", []


def _visible_stem_paths(context: str, stem: str) -> list[str]:
    """DISTINCT visible (already read/written) full paths whose basename's
    stem exactly matches ``stem``, ``.py``, not ``test_*``-named, sorted
    for determinism (the same candidate discipline as the globbed MATCH
    step — review blocker 2026-07-10: any-extension + set-order pick
    shipped a test_storage.json deliverable). Scans full paths directly off
    ``_VISIBLE_HEADER_RE`` rather than reusing ``_visibility``'s basename-
    collapsed set (issue #148 round 2 MAJOR A): two DISTINCT paths can
    share one basename (``/srv/app/telemetry.py`` and
    ``/vendor/telemetry.py`` both look like "telemetry.py" to a
    basename-only check) — a basename-only scan collapses them into
    "exactly one match" and grounds ambiguously, where the complete-listing
    MATCH step would have refused, naming both. Shared by ``_discovery``'s
    "no listing yet" and "truncated listing" (issue #148 M3) fallback
    branches — a truncated glob listing disables LISTING-based grounding
    only, so a file already visible from a prior read/write still grounds
    either way.
    """
    paths = {
        path for path, variant in _VISIBLE_HEADER_RE.findall(context) if not variant
    }
    return sorted(
        path
        for path in paths
        if path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower() == stem
        and path.endswith(".py")
        and not path.rsplit("/", 1)[-1].startswith("test_")
    )


def _visible_stem_result(context: str, stem: str) -> tuple[str, str, str] | None:
    """The visible-file fallback shared by ``_discovery``'s "no listing yet"
    and "truncated listing" (issue #148 M3) branches: exactly one DISTINCT
    visible path names the file (nothing left to discover), several refuse
    rather than guess — counted over paths, not basenames (round 2 MAJOR
    A) — and no match at all returns ``None`` so the caller supplies its
    own next step (issue a glob request, or the truncation-specific
    refusal). The multi-match refusal mirrors the glob-listing MATCH
    step's own wording, naming the distinct paths."""
    paths = _visible_stem_paths(context, stem)
    if len(paths) == 1:
        # the stem IS a visible file — nothing to discover, but it is
        # still the turn's named file (live finding 2026-07-10: without
        # this a retried module turn shipped to test_solution.py)
        return "", paths[0].rsplit("/", 1)[-1], ""
    if len(paths) > 1:
        listed = ", ".join(paths)
        return (
            "",
            "",
            f"multiple visible files match '{stem}': {listed} — please name one",
        )
    return None


# --- issue #182 slice D: discovery before an unnamed-file build ----------
# docs/plans/2026-09-11-182-existing-repo-shape-design.md; the daily-driver
# probe's turn 6 harm (docs/plans/2026-09-11-daily-driver-probe/): a build
# turn naming no file, and whose module-stem phrasing never even fires (no
# "existing" verb, no stem phrasing to extract), minted a parallel
# `solution.py` beside a package that already implemented the domain. The
# glob round reuses the SAME single-stem seam _module_stem's turns already
# issue — the stem "py", since every non-test .py basename's own extension
# trivially contains the substring "py", so `**/*py*` (the existing
# template) discovers the whole non-test .py surface without a second
# pattern shape (``_globbed_candidates`` already filters to ``.py``,
# non-``test_*``).
_UNNAMED_BUILD_GLOB_STEM = "py"

# The unnamed-file build has no module stem to substring-match against (the
# ask never named one) — the MATCH signal is instead which candidate paths
# name a domain word the ask ALSO names, exactly (review record
# docs/plans/2026-09-11-182-d-review/ — see the design brief's slice-D
# Implementation notes for the two measured wrong-match findings that
# retired the earlier prefix-stemming approach). Split each identifier-
# shaped token on underscores AND CamelCase boundaries (including an
# acronym run followed by a capitalized word, so "HTTPServer" contributes
# {"http", "server"}, not one fused token) so "TodoStore" contributes
# {"todo", "store"} the same way "add_priority" contributes {"add",
# "priority"} — the ask-side sibling of ``_basename_components``'s
# component discipline (len >= 3, non-digit).
_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Test-infrastructure paths a domain-word match must never land on (review
# Finding 1): a basename starting with test_ was already excluded by
# _globbed_candidates; this adds the common non-test_*-named pytest
# fixtures — any path under a tests/ or test/ directory, plus the
# conftest.py/setup.py basenames wherever they sit — so an ask with no real
# match never uniquely resolves to the project's own test plumbing.
_EXCLUDED_UNNAMED_BUILD_BASENAMES = frozenset({"conftest.py", "setup.py"})
_EXCLUDED_UNNAMED_BUILD_DIRS = frozenset({"tests", "test"})


def _is_unnamed_build_candidate(path: str) -> bool:
    """True unless ``path`` is test infrastructure (Finding 1): a basename
    of ``conftest.py``/``setup.py``, or any path with a ``tests``/``test``
    directory component. Applied ON TOP OF ``_globbed_candidates``'s own
    ``.py``/not-``test_*`` filter, never in place of it."""
    parts = path.split("/")
    if parts[-1] in _EXCLUDED_UNNAMED_BUILD_BASENAMES:
        return False
    return not any(part in _EXCLUDED_UNNAMED_BUILD_DIRS for part in parts[:-1])


def _identifier_word_parts(token: str) -> list[str]:
    """Split one identifier-shaped token on underscores and CamelCase
    boundaries: "TodoStore" -> ["Todo", "Store"]; "HTTPServer" -> ["HTTP",
    "Server"]; "add_priority" -> ["add", "priority"]; a plain lowercase
    word survives whole."""
    parts: list[str] = []
    for chunk in token.split("_"):
        if chunk:
            parts.extend(_CAMEL_SPLIT_RE.split(chunk))
    return parts


def _ask_identifier_components(task: str) -> set[str]:
    """Every identifier-shaped token's word-components across the whole ask,
    unioned (issue #182 slice D's unnamed-file MATCH step). Scans the
    ORIGINAL-case task text — lowercasing first (as ``_explain_stems``
    does) would erase the CamelCase boundaries the split above relies on.
    Filler words and build verbs (``_STEM_STOPWORDS``, the same curated set
    ``_module_stem`` already excludes from stem candidacy) are dropped —
    they never name a domain concept.
    """
    components: set[str] = set()
    for match in _IDENTIFIER_TOKEN_RE.finditer(task):
        for part in _identifier_word_parts(match.group(0)):
            lowered = part.lower()
            if (
                len(lowered) >= 3
                and not lowered.isdigit()
                and lowered not in _STEM_STOPWORDS
            ):
                components.add(lowered)
    return components


def _identifier_match(ask_components: set[str], path: str) -> bool:
    """True when an ask identifier EQUALS ``path``'s whole basename-stem, or
    one of its ``_basename_components``, exactly (review rework: no prefix
    or substring matching of any length — Finding 2 measured a 4-char-
    prefix stand-in for stemming confidently matching unrelated words,
    "store" against both "story.py" and "storefront.py"). Resolving an
    identifier like ``TodoStore`` to the file that actually DEFINES it
    (rather than one that merely shares a naming root) is the content-grep
    rung's job (#121, the ``need-grep`` seam) — a follow-up, not this MATCH
    step."""
    basename = path.rsplit("/", 1)[-1]
    stem = basename[:-3].lower() if basename.endswith(".py") else basename.lower()
    if stem in ask_components:
        return True
    return bool(_basename_components(basename) & ask_components)


_CANDIDATE_LIST_CAP = 10


def _format_candidate_list(paths: list[str]) -> str:
    """A capped, human-readable listing of candidate paths — #148's
    truncation-wording discipline (cap, "and N more") extended to the
    unnamed-file build's refusal."""
    shown = paths[:_CANDIDATE_LIST_CAP]
    listed = ", ".join(shown)
    remainder = len(paths) - len(shown)
    if remainder > 0:
        listed += f", and {remainder} more"
    return listed


def _unnamed_build_discovery(task: str, context: str) -> tuple[str, str, str]:
    """(glob stem to request, matched path, refusal reason) for an unnamed-
    file build turn (issue #182 slice D) — the harm turn 6 of the daily-
    driver probe recorded: no file named, no "existing" verb or matched
    module-stem phrasing, so the turn built greenfield beside a package
    that already implemented the domain and shipped a parallel
    `solution.py`.

    One glob round for the whole non-test .py surface (the "py" stem
    above), then a MATCH step keyed on the ask's own identifiers rather
    than a named stem:
    - no listing yet -> request the glob round.
    - a truncated listing -> the #148 wording, never a false "no match".
    - the RAW listing holds no `test_*`-excluded candidate at all (empty,
      or every path `test_*`-named) -> greenfield, unchanged (solution.py
      downstream) — the recorded bound: a workspace whose only .py files
      are `test_*`-shaped still mints solution.py.
    - the raw listing holds candidates, but EVERY one is test
      infrastructure by Finding 1's exclusion (`conftest.py`, `setup.py`,
      or under a `tests`/`test` directory) -> an honest refusal naming
      them, never a silent match against the project's own test plumbing.
    - exactly one (non-test-infrastructure) candidate's stem or components
      EXACTLY match one of the ask's own identifiers -> that path becomes
      the turn's named file (the existing read seam takes over).
    - several candidates match, or none do over a non-empty candidate
      listing -> an honest refusal naming the files, never a guess.
    """
    result = _globbed_candidates(context, _UNNAMED_BUILD_GLOB_STEM)
    if result is None:
        return _UNNAMED_BUILD_GLOB_STEM, "", ""
    raw_candidates, truncated = result
    if truncated:
        return (
            "",
            "",
            (
                "the workspace listing was cut at "
                f"{_GLOB_MAX_PATHS} paths, so I can't tell which files "
                "match — please name the file"
            ),
        )
    if not raw_candidates:
        return "", "", ""
    candidates = [path for path in raw_candidates if _is_unnamed_build_candidate(path)]
    if not candidates:
        # Finding 1: the listing was non-empty, but every match is test
        # infrastructure (conftest.py/setup.py/under tests or test) — the
        # workspace does hold SOMETHING, so this is distinct from the
        # genuinely-empty/only-test_*-named greenfield case above; refuse
        # honestly rather than mint past it.
        listed = _format_candidate_list(raw_candidates)
        return (
            "",
            "",
            (
                "the workspace only holds test infrastructure for this "
                f"ask: {listed}. Please name the file"
            ),
        )
    ask_components = _ask_identifier_components(task)
    matched = [path for path in candidates if _identifier_match(ask_components, path)]
    if len(matched) == 1:
        return "", matched[0], ""
    if not matched:
        listed = _format_candidate_list(candidates)
        return (
            "",
            "",
            (
                "no file in the workspace matches this ask — the workspace "
                f"holds: {listed}. Please name the file"
            ),
        )
    listed = _format_candidate_list(matched)
    return (
        "",
        "",
        f"multiple files could match this ask: {listed} — please name one",
    )


def _stem_discovery(context: str, stem: str) -> tuple[str, str, str]:
    """The module-stem MATCH step (issue #83 discovery), extracted from
    ``_discovery`` unchanged so issue #182 slice D's unnamed-file fallback
    (below) can share its listing-scan/truncation/visible-fallback shape
    without duplicating it.

    A truncated listing (issue #148 M3) is a third state: LISTING-based
    matching is disabled, but the visible-file fallback still runs (a prior
    read grounds the file regardless of this round's glob), and the
    honest-refusal wording says so truthfully (BLOCKER 1) — never the "no
    file matching" claim, which the truncated block itself may contradict.
    """
    result = _globbed_candidates(context, stem)
    if result is None:
        visible_result = _visible_stem_result(context, stem)
        return visible_result if visible_result is not None else (stem, "", "")
    candidates, truncated = result
    if truncated:
        visible_result = _visible_stem_result(context, stem)
        if visible_result is not None:
            return visible_result
        return (
            "",
            "",
            (
                f"the workspace listing for '{stem}' was cut at "
                f"{_GLOB_MAX_PATHS} paths, so I can't tell which files "
                "match — please name the file"
            ),
        )
    if len(candidates) == 1:
        return "", candidates[0], ""
    if not candidates:
        return "", "", f"no file matching '{stem}' in the workspace listing"
    listed = ", ".join(candidates)
    return (
        "",
        "",
        (
            f"multiple files match '{stem}' in the workspace listing: {listed}"
            " — please name one"
        ),
    )


# --- issue #185 / arc 1, workspace-aware routing (docs/plans/2026-09-11-
# workspace-aware-routing-design.md) — whether a NAMED destination already
# exists in the client workspace is a fact about the workspace listing, never
# the ask's verb (the invariant docs/plans/2026-09-11-182-d-live-rows/ row 10
# names: "Add a remove(todo_id) method to ... todo/storage.py" shipped a
# blind overwrite because no fix/update verb led the ask, so _EXISTING_RE
# never fired and no read was ever requested). Rides the SAME "py"-stem glob
# seam slice D added — a named destination has nothing new to DISCOVER (the
# path is already known), only something to CONFIRM.
def _named_destination_matches(named_file: str, listing_paths: list[str]) -> list[str]:
    """Listed paths that name the SAME destination as ``named_file``: exact
    equality, or a path-suffix match after normalising the client's absolute
    workspace-root prefix away (component-wise, never a bare string
    ``endswith`` — that would let ``torage.py`` wrongly suffix-match
    ``storage.py``) when ``named_file`` already carries a directory; basename
    equality when ``named_file`` is a bare basename (the ask never said which
    directory) — every listed path sharing that basename is returned so the
    caller can refuse an ambiguous bare name naming all of them, exactly as
    the unnamed-file MATCH step already does for two equally-named
    candidates."""
    if "/" in named_file:
        named_parts = named_file.split("/")
        return [
            path
            for path in listing_paths
            if path.split("/")[-len(named_parts) :] == named_parts
        ]
    return [path for path in listing_paths if path.rsplit("/", 1)[-1] == named_file]


def _named_build_discovery(context: str, named_file: str) -> tuple[str, str, str]:
    """(needs_glob, glob_file, refusal) for a NAMED destination on a build
    turn carrying no fix/update verb (arc 1, issue #185): existence decides
    the read, never the verb.

    - already visible THIS SESSION (review finding 2: a same-session
      ``[wrote ...]`` or ``[read ...]`` block for this basename) -> exists,
      no glob round needed at all; glob_file = named_file, unchanged — the
      existing read seam takes over, and ``_files_to_request``'s own
      visibility check already skips a redundant read (a write's content is
      already known; a prior read already grounds it) — the build proceeds
      with the prior content already in context, exactly as a fix-verb ask
      does today when its target is already visible.
    - no listing yet -> request ONE glob round (the shared "py" stem seam).
    - a truncated listing (#148) -> named_file's presence is UNKNOWN, not
      absent; request the read anyway (glob_file = named_file, unchanged)
      rather than claim absence from an incomplete listing — a subsequent
      read failure that reports the file absent then falls through to
      greenfield (``_files_to_request``), never a refusal for a file that
      turns out not to exist.
    - a complete listing: named_file present (``_named_destination_matches``)
      -> exists; glob_file = named_file, UNCHANGED — the ask's own naming is
      preserved, never rewritten to the client's absolute listing path — so
      the existing read seam fires next, exactly as a fix-verb ask does
      today.
    - a bare-basename ask matching two or more listed paths -> refuse naming
      all of them (D's own bound: an honest ask, not a guess).
    - a directory-qualified ask whose suffix match finds nothing, but the
      listing is SHALLOWER than the ask's own naming (review finding 1: a
      workspace-root/glob-anchor mismatch — the client's glob returned bare
      basenames while the ask named a directory-qualified path) -> fall
      back to basename equality; exactly one match is existence UNKNOWN,
      not confirmed, so it takes the SAME path as a truncated listing:
      request the read of the ask's OWN path (never rewritten to the
      listing's shallower one) rather than confidently claim absence; two
      or more basename matches -> refuse naming them.
    - absent from a complete listing (no suffix match, and no basename
      fallback match either) -> greenfield, unchanged: "", "", "".
    """
    visible, _ = _visibility(context)
    if named_file.rsplit("/", 1)[-1] in visible:
        return "", named_file, ""
    listing = _latest_glob_listing(context)
    if listing is None:
        return _UNNAMED_BUILD_GLOB_STEM, "", ""
    if listing.truncated:
        return "", named_file, ""
    matches = _named_destination_matches(named_file, listing.paths)
    if not matches and "/" in named_file:
        basename = named_file.rsplit("/", 1)[-1]
        matches = [
            path for path in listing.paths if path.rsplit("/", 1)[-1] == basename
        ]
    if len(matches) > 1:
        listed = ", ".join(matches)
        return (
            "",
            "",
            f"multiple files match '{named_file}': {listed} — please name one",
        )
    if matches:
        return "", named_file, ""
    return "", "", ""


def _needs_companion_listing(context: str) -> bool:
    """A companion turn with no workspace listing yet must glob first
    (#123): whether the test file exists is the listing's call."""
    return _latest_glob_listing(context) is None


_GLOB_EMPTY_LINE = "assistant: [globbed py (failed)] empty glob result"


def _listing_is_unusable(context: str) -> bool:
    """The latest ``[globbed ...]`` block is a failed one that did not just
    find nothing (a pattern echo the serve never issued): not a listing."""
    heads = [
        line
        for line in _column_lines(context)
        if line.startswith("assistant: [globbed ")
    ]
    return bool(heads) and " (failed)]" in heads[-1] and heads[-1] != _GLOB_EMPTY_LINE


def _companion_root(context: str) -> str:
    """The workspace root this turn's complete listing shows, or ``""``: a
    truncated listing is a sample whose common directory can be deeper than
    the real root, so it names none."""
    listing = _latest_glob_listing(context)
    if listing is None or listing.truncated:
        return ""
    return _glob_listing_root(context)


def _is_that_path(path: str, wanted: str, root: str) -> bool:
    """``path`` names ``wanted``: equal (a leading ``./`` aside), or the
    absolute path a client returns when it is exactly ``root`` + ``/`` +
    ``wanted``. With no known root an absolute path is not known to be this
    file, and a same-named file in another directory never is."""
    while path.startswith("./"):
        path = path[2:]
    return path == wanted or bool(root and path == f"{root}/{wanted}")


def _companion_test_read(
    context: str, tests_file: str, read_paths: list[str]
) -> tuple[list[str], str]:
    """(test file to read, refusal reason) for a companion turn (#123).

    The serve never lets the client overwrite a test file nobody read, or
    one it read in an earlier turn (the user may have edited it since): an
    existing file needs an untruncated read of THAT path, made this turn.
    The listing decides existence. Shown by the listing -> read it; absent
    from a complete listing -> a new file; a listing that is missing, cut
    off or unusable, or a read that failed or was cut -> refuse the whole
    turn, because a client overwrites a file it never read without
    complaint. A same-named file in another directory is never a view of
    this one."""
    root = _companion_root(context)
    visible = {
        path
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
        if not variant and _is_that_path(path, tests_file, root)
    }
    if any(_is_that_path(path, tests_file, root) for path in read_paths):
        return _this_turn_view(context, tests_file, visible, root)
    basename = tests_file.rsplit("/", 1)[-1]
    if any(path.rsplit("/", 1)[-1] == basename for path in read_paths):
        # a read of a file by that name came back, but nothing settles that
        # it is THIS path (no root); asking again would loop
        return [], (
            f"a read came back for a file named {basename} that cannot be "
            f"matched to {tests_file}; nothing was written"
        )
    return _listing_verdict(context, tests_file, bool(visible))


def _this_turn_view(
    context: str, tests_file: str, visible: set[str], root: str
) -> tuple[list[str], str]:
    """The test file was read THIS turn: that read must have come back whole,
    as exactly one view of that path, and the view must be the read itself:
    a failed read leaves an earlier write of the file in the context, which
    is not what the client just returned."""
    attempts = [
        _attempt_reason(variant, set())
        for path, _, variant in _READ_ATTEMPT_RE.findall(context)
        if variant and _is_that_path(path, tests_file, root)
    ]
    reads = {
        path
        for path, _, variant in _READ_ATTEMPT_RE.findall(context)
        if not variant and _is_that_path(path, tests_file, root)
    }
    visible = visible & reads
    if attempts:
        return [], (
            f"could not read {tests_file}: {attempts[-1]}; nothing was written"
        )
    if len(visible) == 1:
        return [], ""
    return [], f"{tests_file} was not read in full; nothing was written"


def _listing_verdict(
    context: str, tests_file: str, stale_view: bool
) -> tuple[list[str], str]:
    """Not read this turn: the complete listing decides whether to read it
    (shown), treat it as new (absent), or refuse (anything unclear)."""
    listing = _latest_glob_listing(context)
    if listing is None or _listing_is_unusable(context):
        return [], (
            f"no usable workspace listing to tell whether {tests_file} exists; "
            "nothing was written"
        )
    if listing.truncated:
        return [], (
            f"the workspace listing was cut off, so I cannot tell whether "
            f"{tests_file} exists; nothing was written"
        )
    matches = _named_destination_matches(tests_file, listing.paths)
    folded = _named_destination_matches(
        tests_file.casefold(), [p.casefold() for p in listing.paths]
    )
    if len(folded) > len(matches):
        # a case-insensitive client filesystem would write over that file
        return [], (
            f"the workspace listing does not settle whether {tests_file} "
            "exists; nothing was written"
        )
    if not matches and "/" in tests_file:
        basename = tests_file.rsplit("/", 1)[-1]
        matches = [p for p in listing.paths if p.rsplit("/", 1)[-1] == basename]
        if matches:
            return [], (
                f"the workspace listing does not settle whether {tests_file} "
                "exists; nothing was written"
            )
    if len(matches) > 1:
        return [], (
            f"several files in the workspace match {tests_file}; "
            "nothing was written"
        )
    if matches:
        return [tests_file], ""
    if stale_view:
        return [], (
            f"an earlier view of {tests_file} is stale and the listing no "
            "longer shows it; nothing was written"
        )
    return [], ""


def _discovery(
    task: str,
    context: str,
    tests_primary: bool,
    has_build_signal: bool,
    named_file: str = "",
    tests_file: str = "",
) -> tuple[str, str, str]:
    """(glob stem to request, matched path, refusal reason) — at most one is
    non-empty (issue #83 discovery, design 2026-07-10).

    One glob round per turn: a workspace-needing turn naming a module stem
    but no source file requests ONE listing; once a ``[globbed]`` block
    exists the deterministic MATCH step (``_stem_discovery``) takes over —
    exactly one candidate becomes the turn's named file (the existing read
    seam fires next); zero or several candidates refuse honestly, never
    re-glob.

    Issue #182 slice D: a build turn with no module-stem phrasing to match
    (no "existing" verb, or one with no stem the phrasings could extract)
    falls through to ``_unnamed_build_discovery`` instead of silently
    skipping discovery — never for ``tests_primary``, which already had its
    shot above via ``wants_existing``. ``named_file`` is the turn's ALREADY
    -known target (``turn["file"]`` or a task-text extraction) — a turn
    that names one has nothing to discover regardless of which of those two
    sources it came from.

    Issue #185 / arc 1: a NAMED destination whose ask carries no fix/update
    verb (``wants_existing`` False here) falls through to
    ``_named_build_discovery`` instead of skipping outright — the workspace
    listing, not the verb, now decides whether it already exists. A
    fix/update-verb-led ask (``wants_existing`` True) is untouched: it
    already requests the read directly, with no glob, before this arc — so
    is ``tests_primary`` (#123's scope, not this arc's). The listing this
    arc reads is ``.py``-only (the shared "py" stem seam), so a non-``.py``
    destination (``README.md``) never enters this branch either — recorded
    bound, today's verb-based behavior continues for it.
    """
    wants_existing = tests_primary or (
        has_build_signal and bool(_EXISTING_RE.search(task))
    )
    extracted_file = named_file or _extract_file(task)
    if extracted_file:
        if tests_file and _needs_companion_listing(context):
            # #123: whether the named test file exists is the listing's
            # call, whatever the verb; ask for it before any read.
            return _UNNAMED_BUILD_GLOB_STEM, "", ""
        if wants_existing:
            return "", "", ""
        if has_build_signal and extracted_file.endswith(".py"):
            return _named_build_discovery(context, extracted_file)
        return "", "", ""
    stem = _module_stem(task) if wants_existing else ""
    if stem:
        return _stem_discovery(context, stem)
    if has_build_signal and not tests_primary:
        return _unnamed_build_discovery(task, context)
    return "", "", ""


# Rung 2, convergent-fix design: a deterministic failure-shape signal over
# the LATEST [ran ...] block, read via the shared block parser (_helpers,
# the same one run_verdict reads) so a forged block in user text can never
# feed the classifier — the selector is column-0-anchored block structure,
# never raw text (spoof-probe requirement).
# Includes the pytest-printed SUBCLASS names, not just the bases: an in-test
# ``import missing`` reports FAILED (not a collection ERROR) with
# ``ModuleNotFoundError`` — the ImportError subclass, the most common import
# failure — and a bad indent reports IndentationError/TabError (SyntaxError
# subclasses). Matching only the bases classified those localized and burned
# a re-fix round, against the fail-closed-to-structural intent.
_STRUCTURAL_ERROR_RE = re.compile(
    r"^E\s+(?:NameError|ModuleNotFoundError|ImportError"
    r"|IndentationError|TabError|SyntaxError)\b",
    re.MULTILINE,
)
_FAILSHAPE_SUMMARY_RE = re.compile(
    r"\b(?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed"
    r"|warnings?)|no tests ran)\b.*\bin [\d.]+s\b",
    re.IGNORECASE,
)
_FAILSHAPE_TAIL_LINES = 3
# The "small threshold" the design names without pinning a number; kept
# local and named so ladder evidence can retune it without touching the
# routing shape.
_LOCALIZED_MAX_FAILED = 3


def _failshape_count(pattern: str, summary: str) -> int:
    match = re.search(pattern, summary)
    return int(match.group(1)) if match else 0


# Evidence that a failing test exercises the turn's target (#182): a
# pytest traceback location (``path/to/file.py:LINE: ErrorName``, column 0
# of the de-indented block body) or a short-summary id
# (``FAILED path/to/test_file.py::test_name - message``).
_TRACEBACK_LOCATION_RE = re.compile(r"^([^\s:]+\.py):\d+: ", re.MULTILINE)
_FAILED_TEST_ID_RE = re.compile(r"^FAILED ([^\s:]+\.py)::", re.MULTILINE)


def _same_workspace_path(left: str, right: str) -> bool:
    """One file, as pytest and the serve both print it: relative to the
    client's working directory, so equal after a leading ``./``. A suffix is
    not a match: ``todo/storage.py`` is not ``storage.py``."""
    return left.removeprefix("./") == right.removeprefix("./")


def _target_in_workspace(context: str, target: str) -> str:
    """``target`` as a root-relative path, or "" when it cannot be placed.
    A relative target is already that. An absolute one has to have a root
    stripped off it, and only an established listing's root is known (the
    suffix match, the common directory of several headers and the bare
    basename are guesses that can sit one level too deep): it then takes
    the form the workspace reader gives the block that names it."""
    if not target.startswith("/"):
        return target.removeprefix("./")
    raw = _raw_workspace_entries(context)
    placed, rule = _resolve_workspace_entries(context, target)
    if rule != "glob" or not _listing_is_established(context):
        return ""
    for (raw_path, _), (path, _) in zip(raw, placed, strict=True):
        if raw_path == target and not path.startswith("/"):
            return path
    return ""


def _relative_import_base(path: str, level: int) -> list[str] | None:
    """The package parts a ``level``-dot relative import in the file at
    ``path`` starts from: level 1 is the file's own directory, each further
    level one directory up. ``None`` when it climbs above the root."""
    directory = path.split("/")[:-1]
    if level - 1 > len(directory):
        return None
    return directory[: len(directory) - (level - 1)]


def _imported_module_names(source: str, path: str) -> set[str] | None:
    """Every dotted module name the file ``path`` (root-relative) imports,
    with relative imports resolved against ``path`` (a package's parents
    included, ``from pkg import name`` also as ``pkg.name``); ``None`` when
    the source does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base: list[str] | None = []
            if node.level:
                base = _relative_import_base(path, node.level)
            if base is None:
                continue
            prefix = ".".join(base + (node.module.split(".") if node.module else []))
            modules = [prefix] if prefix else []
            modules += [f"{prefix}.{a.name}".lstrip(".") for a in node.names]
        else:
            continue
        for module in modules:
            parts = module.split(".")
            names.update(".".join(parts[: i + 1]) for i in range(len(parts)))
    return names


def _failing_test_files(body: str) -> list[str]:
    """The distinct file paths of the ``FAILED <file>::<test>`` ids in a run
    block body, in output order."""
    return list(dict.fromkeys(_FAILED_TEST_ID_RE.findall(body)))


def _requestable_test_path(path: str) -> bool:
    """A relative ``.py`` path that stays inside the workspace root: never
    absolute, never ``~``-rooted, never a backslash or a ``..`` component."""
    return (
        path.endswith(".py")
        and not path.startswith(("/", "~"))
        and "\\" not in path
        and ".." not in path.split("/")
    )


def _refix_reads(context: str, target: str) -> list[str]:
    """The failing test files of the latest run to READ before deciding on a
    re-fix (#182): at most ``_LOCALIZED_MAX_FAILED``, each only when it is
    neither in view nor already attempted (a failed, truncated or oversize
    read is attempted and never requested again, so the round cannot loop).
    """
    run = _latest_ran_block(context)
    if run is None:
        return []
    in_view = [path for path, _ in _resolve_workspace_entries(context, target)[0]]
    attempted = [path for path, _, _ in _READ_ATTEMPT_RE.findall(context)]
    seen = in_view + attempted
    reads = [
        path
        for path in _failing_test_files(run[3])
        if _requestable_test_path(path)
        and not any(_same_workspace_path(path, known) for known in seen)
    ]
    return reads[:_LOCALIZED_MAX_FAILED]


def _imports_target(imported: set[str], target: str) -> bool:
    """Whether one of the ``imported`` dotted names is ``target``'s module.
    ``a.b`` names the files ``a/b.py`` and ``a/b/__init__.py``; one is the
    target when it equals ``target`` or is a suffix of it under a ``/``
    boundary, which covers a ``src`` layout (``todo/storage.py`` for
    ``src/todo/storage.py``). ``target`` is root-relative when the serve
    could place it, else the client's absolute spelling."""
    target = target.removeprefix("./")
    for name in imported:
        stem = name.replace(".", "/")
        for candidate in (f"{stem}.py", f"{stem}/__init__.py"):
            if target == candidate or target.endswith("/" + candidate):
                return True
    return False


def _refix_evidence(context: str, target: str) -> bool:
    """True when a failing test in the LATEST ``[ran ...]`` block exercises
    ``target``: the failure output names ``target`` in a traceback location,
    or a failing test id belongs to a test file in view that imports the
    target's module. Anything unknown (a test file not in view, one that does
    not parse) is not evidence, so the red verdict stays terminal."""
    run = _latest_ran_block(context)
    if run is None or not target:
        return False
    body = run[3]
    placed = _target_in_workspace(context, target)
    if placed and any(
        _same_workspace_path(path, placed)
        for path in _TRACEBACK_LOCATION_RE.findall(body)
    ):
        return True
    in_view = _resolve_workspace_entries(context, target)[0]
    for failing in _failing_test_files(body):
        for path, source in in_view:
            if _same_workspace_path(path, failing):
                imported = _imported_module_names(source, path)
                if imported and _imports_target(imported, placed or target):
                    return True
    return False


def _failure_shape(context: str, target: str = "") -> str:
    """ "structural", "localized" or "unevidenced" for the LATEST
    ``[ran ...]`` block.

    Fails CLOSED to structural: a collection ERROR, a NameError/ImportError/
    SyntaxError in the traceback, zero tests collected, every test failing,
    more than the small threshold failing, or an unparseable summary all
    stay structural — only a summary with at least one pass and a small,
    non-error failure count is localized. A localized run with no failing
    test shown to exercise ``target`` is "unevidenced" (#182): the re-fix
    does not fire and the red verdict is reported as it is.
    """
    run = _latest_ran_block(context)
    if run is None:
        return "structural"
    _, variant, _, body = run
    if variant == "failed":
        return "structural"  # the run command itself never executed
    if _STRUCTURAL_ERROR_RE.search(body):
        return "structural"
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    summary = ""
    for line in reversed(lines[-_FAILSHAPE_TAIL_LINES:]):
        if _FAILSHAPE_SUMMARY_RE.search(line):
            summary = line
            break
    if not summary:
        return "structural"
    failed = _failshape_count(r"\b(\d+) failed\b", summary)
    passed = _failshape_count(r"\b(\d+) passed\b", summary)
    errors = _failshape_count(r"\b(\d+) errors?\b", summary)
    if errors > 0 or passed == 0:
        return "structural"
    if not (1 <= failed <= _LOCALIZED_MAX_FAILED):
        return "structural"
    return "localized" if _refix_evidence(context, target) else "unevidenced"


def _outcome_clause(kind: str, reason: str) -> str:
    """The honest, kind-specific outcome phrase for a non-shipped ledger
    entry (review round 1 blocker 2 / major 2) — never claims a SPECIFIC
    gate the record doesn't support: a seat-contract miss is never called
    an accept-gate rejection, and a read/glob/build-invalid refusal is
    never attributed to either gate. "" for an unrecognized kind — the
    caller fails CLOSED to disclosing uncertainty instead of guessing."""
    if kind == _REJECTED_CONTRACT:
        return "did not clear the seat contract"
    if kind == _REJECTED_GATE:
        return "was rejected by the accept gate"
    if kind == _REFUSED:
        return f"was refused: {reason}" if reason else "was refused"
    return ""


# Ledger outcome kinds (review round 1 blocker 2), mirrored from the caller
# (serving_ensemble_caller._SHIPPED/_REJECTED_CONTRACT/_REJECTED_GATE/
# _REFUSED) — classify never mints a ledger entry itself, only reads the
# kind the caller already recorded, so these are read-side constants only.
_SHIPPED = "shipped"
_REJECTED_CONTRACT = "rejected_contract"
_REJECTED_GATE = "rejected_gate"
_REFUSED = "refused"


class _Disclosure(NamedTuple):
    """The first-ask disclosure clause's ingredients (review round 1
    blocker 2c): the verbatim first ask, its outcome KIND, and (for
    "refused") the wire reason. Empty fields mean nothing to disclose."""

    ask: str = ""
    kind: str = ""
    reason: str = ""


_NO_DISCLOSURE = _Disclosure()


def _recall_select(turn: dict, context: str) -> tuple[str, str, str, _Disclosure]:
    """(case, ask, path, disclosure) — deterministic ordinal SELECTION over
    the caller's ask-outcome ledger (#82 deep recall; disclosure extension
    #133, docs/plans/2026-07-17-recap-grounding-design.md; review round 1
    blocker 2c anchors disclosure on the EARLIEST LEDGERED entry), independent
    of detection.

    ``case``: "grounded" (the first SHIPPED build is visible -> ride the
    grounded explainer via a named_file injection), "built_deep" (shipped but
    windowed out of the context -> name it, defer the body to a read), or
    "none" (nothing shipped this session). Selection over "shipped" entries
    stays #82's exact behavior — an entry with no ``outcome`` key (the
    pre-#133/#134 ledger shape) is treated as shipped, so the existing
    ordinal-recall test suite is unaffected.

    ``disclosure`` carries the ledger's FIRST entry's ask/kind/reason when
    that entry is not itself shipped — i.e. when the very first thing the
    user asked for is not the same as the first thing that shipped. Every
    build-reachable emit terminal mints a ledger entry now (blocker 2a/2b:
    "Refused:" is recognized alongside the seat-contract/accept-gate
    prefixes), so the earliest entry IS the first build-outcome ask, no
    prose inference required. Empty when nothing was ever rejected/refused,
    or when nothing ever shipped (the "none" case already says so honestly;
    there is no shipped fact to disclose alongside).
    """
    ledger = turn.get("recall_ledger") or []
    valid = [entry for entry in ledger if isinstance(entry, dict)]
    shipped = [entry for entry in valid if entry.get("outcome", "shipped") == _SHIPPED]
    first = shipped[0] if shipped else {}
    path = str(first.get("path", ""))
    ask = str(first.get("ask", ""))
    if not path:
        return "none", "", "", _NO_DISCLOSURE
    disclosure = _NO_DISCLOSURE
    first_entry = valid[0]
    first_outcome = str(first_entry.get("outcome", "shipped"))
    if first_outcome != _SHIPPED:
        disclosure = _Disclosure(
            ask=str(first_entry.get("ask", "")),
            kind=first_outcome,
            reason=str(first_entry.get("reason", "")),
        )
    visible, _ = _visibility(context)
    if path.rsplit("/", 1)[-1] in visible:
        return "grounded", ask, path, disclosure
    return "built_deep", ask, path, disclosure


def _recall_message(
    case: str, ask: str, path: str, disclosure: _Disclosure = _NO_DISCLOSURE
) -> str:
    """The honest, deterministic recall answer. Framed as what SHIPPED
    (structural), never as an unverifiable "asked" — except the disclosure
    clause (#133), which states the first ask's recorded outcome as a
    ledger FACT, kind-specific (review round 1 blocker 2 / major 2), never
    a guess at what it "was". An unrecognized disclosure kind fails CLOSED
    to disclosing uncertainty rather than claiming a gate."""
    clause_text = ""
    if disclosure.ask:
        clause = _outcome_clause(disclosure.kind, disclosure.reason)
        if clause:
            clause_text = (
                f'The first thing you asked me to build ("{disclosure.ask}") '
                f"{clause} — nothing shipped for it. "
            )
        else:
            clause_text = (
                "I can't confirm the outcome of your first ask from the "
                "record. "
            )
    if case == "none":
        return "Nothing has been built in this session yet."
    if case == "built_deep":
        return (
            f"{clause_text}The first thing that actually shipped was `{path}` "
            f"(from your request '{ask}'). Ask me to read `{path}` and I'll "
            "explain what it does."
        )
    if case == "grounded" and clause_text:
        return (
            f"{clause_text}The first thing that actually shipped was `{path}` "
            f"(from your request '{ask}'). Ask me to explain `{path}` and "
            "I'll walk through what it does."
        )
    return ""


def _recall_route(
    task: str,
    turn: dict,
    context: str,
    is_explain: bool,
    named_file: str,
    named_basename: str,
) -> tuple[str, str, bool, str, bool]:
    """Resolve an ordinal-recall turn to routing effects: (named_file,
    named_basename, is_recall_answer, recall_answer, defer_recall).

    Two detection layers over one structural selector (#82 design doc):
    - STRUCTURAL floor (``_RECALL_RE``): a tight-anchored recall resolves here
      with NO decider — grounded rewrites named_file for inline grounded-
      explain; a non-grounded case sets the honest recall_answer + the routing
      flag.
    - MODEL extension (``_MAYBE_RECALL_RE``): a loose first-ordinal explain the
      tight regex missed, with no named file, defers to the guarded decider
      (``defer_recall``). The honest answer is pre-computed for resolve to
      apply on a recall vote; grounded collapses into the "ask me to read"
      message on this path so resolve stays a thin merge.
    A non-recall turn returns no effects.

    #133 disclosure: when the FIRST ask in the ledger was rejected/refused,
    the grounded case ALSO answers deterministically (never rides the
    explainer seat) — doctrine 9, no model judgment on an honesty-critical
    path. The plain (no disclosure owed) grounded case keeps its routing
    byte-for-byte.
    """
    if not is_explain:
        return named_file, named_basename, False, "", False
    if _RECALL_RE.search(task):
        case, ask, path, disclosure = _recall_select(turn, context)
        if case == "grounded" and not disclosure.ask:
            return path, path.rsplit("/", 1)[-1], False, "", False
        message = _recall_message(case, ask, path, disclosure)
        return named_file, named_basename, True, message, False
    if not named_file and _MAYBE_RECALL_RE.search(task):
        case, ask, path, disclosure = _recall_select(turn, context)
        if case == "built_deep" or (case == "grounded" and disclosure.ask):
            # Finding 2 fail-closed: the first build is windowed out of context
            # (or a disclosure is owed), so an ungrounded explainer could only
            # GUESS or omit a fact the ledger already knows. Answer
            # structurally (no decider) — deterministic honesty on the
            # deep-history case #82 exists for. Over-fire on a concept
            # question is irrelevant-but-true, never a lie.
            message = _recall_message(case, ask, path, disclosure)
            return named_file, named_basename, True, message, False
        # grounded (first build visible, nothing to disclose) or none: the
        # explainer can answer honestly (from the visible wire, or a concept
        # explanation), so let the decider judge recall-vs-concept — a
        # mis-vote here is not a deep-history guess. grounded collapses into
        # the built_deep "ask me to read" message.
        msg_case = "built_deep" if case == "grounded" else case
        message = _recall_message(msg_case, ask, path, disclosure)
        return named_file, named_basename, False, message, True
    return named_file, named_basename, False, "", False


def _memory_interrogative_message(previous_ask: dict, affirm: bool) -> str:
    """The deterministic memory-interrogative answer (#134, docs/plans/
    2026-07-17-recap-grounding-design.md; review round 1 blocker 1 splits
    the template): quote the previous query verbatim from the wire
    (structurally present — the caller supplies it), state its outcome from
    the ask-outcome ledger — shipped (with path), a kind-specific
    rejected/refused clause, or no outcome claim at all when the ask itself
    carried no build outcome (a question, a read).

    ``affirm`` (from ``_SAW_QUERY_RE``) gates the ONLY honest "Yes -" lead:
    seeing/receiving the previous message is structurally certain. Every
    other memory interrogative ("did you run the tests?", "did you delete
    my files?") asks about a proposition the ledger cannot confirm or deny
    wholesale — it only reports the record, never leading with Yes/No.
    Never enumerates beyond what ``previous_ask`` holds.
    """
    ask = str(previous_ask.get("ask", ""))
    if not ask:
        return "I don't have a previous message in this session to confirm."
    outcome = str(previous_ask.get("outcome", ""))
    path = str(previous_ask.get("path", ""))
    paths = previous_ask.get("paths")
    if isinstance(paths, list) and len(paths) > 1:
        path = "` and `".join(str(item) for item in paths)
    reason = str(previous_ask.get("reason", ""))
    # review round 2 minor 2: "your" stays lowercase regardless of the
    # affirmative lead — "Yes — Your..." reads as two capitalized sentence
    # starts stitched together.
    lead = "Yes — your" if affirm else "Your"
    report = f'{lead} previous message was: "{ask}".'
    if outcome == _SHIPPED:
        return f"{report} It shipped as `{path}`."
    clause = _outcome_clause(outcome, reason)
    if clause:
        return f"{report} That build {clause}."
    return report


def _memory_interrogative_route(
    task: str, turn: dict, is_explain: bool, named_file: str
) -> tuple[bool, str]:
    """(is_recall_answer, recall_answer) for a bare memory-interrogative turn
    ("did you.../have you...", #134) — answered on the recall-answer emit
    path, the free explain seat bypassed entirely.

    Never fires on a named-file turn ("did you see storage.py?") — that
    stays on grounded/not-grounded explain, unchanged (what deliberately
    does not change). The caller checks this only after the #82 ordinal-
    recall detectors have had their turn, so a phrasing that matches both
    ("did you build the first thing I asked?") resolves via the more
    specific, already-structural #82 mechanism.
    """
    if not is_explain or named_file or not _MEMORY_INTERROGATIVE_RE.match(task):
        return False, ""
    previous_ask = turn.get("previous_ask")
    if not isinstance(previous_ask, dict):
        previous_ask = {}
    affirm = bool(_SAW_QUERY_RE.match(task))
    return True, _memory_interrogative_message(previous_ask, affirm)


def _recap_route(task: str, turn: dict, named_file: str) -> tuple[bool, str, bool]:
    """(is_recall_answer, recall_answer, defer_recap) for a recap-shaped
    turn ("what have we/you built so far?", "list everything you made",
    review round 1 blocker 3, widened round 2, anchored round 3): mirrors
    #82's two-layer structural-floor + decider-extension pattern.

    - STRUCTURAL floor (``_RECAP_RE``): a tight, anchored recap phrasing
      resolves here with NO decider — the deterministic ledger recap on the
      SAME recall-answer emit path as ordinal recall and memory
      interrogatives, never a model seat.
    - DECIDER extension (``_is_maybe_recap``): a loose recap-flavored turn
      the tight floor did not resolve defers to the guarded decider (a
      "recap" vote alongside #82's "recall"). CRITICAL WIRING (round 2 new
      blocker 3): the ledger recap is PRECOMPUTED here into
      ``recall_answer``, exactly like ``defer_recall`` precomputes its
      message — a decider recap vote always has a structural answer to
      resolve to (``resolve.py``), never falling through to the explainer
      with nothing to say. ``_ledger_recap`` always returns non-empty text,
      so this is impossible by construction, not by convention.

    Review round 3 blocker: this used to also require the caller's global
    ``is_explain`` flag, which forced classify to WIDEN is_explain so a
    bare "list everything you made" (no explain marker, no interrogative
    lead) could even reach this branch — and that widening was itself the
    blocker, since the (then-unanchored) loose match matched build/action
    turns anywhere in the sentence and dragged them onto the explain path
    too (36 routing changes over a 65-input diff against origin/main, only
    7 intended). ``_RECAP_RE``/``_is_maybe_recap`` are now anchored and
    themselves sufficient recap-question signals — the same self-
    sufficiency ``_MEMORY_INTERROGATIVE_RE`` already had (its pattern is a
    strict subset of the interrogative check that feeds ``is_explain``, so
    it never needed is_explain widened for its own sake either).
    ``is_explain`` reverts to origin/main's exact two-clause form; this
    route no longer takes or needs it.

    Review round 4 MAJOR: ``_is_maybe_recap`` additionally guards against a
    specific-artifact relative clause ("the helper you made") that ends on
    its verb exactly like a recap question does — see its own docstring.

    Never fires on a named-file turn.
    """
    if named_file:
        return False, "", False
    if _RECAP_RE.search(task):
        return True, _ledger_recap(turn), False
    if _is_maybe_recap(task):
        return False, _ledger_recap(turn), True
    return False, "", False


def _valid_recall_answer(recall_answer: str, target: str, needs_decider: bool) -> str:
    """recall_answer survives ONLY when the turn's outcome is a recall answer:
    the structural recall-answer step, or a deferred turn heading to the decider
    (needs_decider, where resolve applies or drops it on the vote). A higher-
    priority chain (run/fix) can preempt a recall-phrased turn (e.g. "run the
    tests and tell me the first thing you made" -> run-verdict); clearing the
    stale message keeps emit — which fires on recall_answer PRESENCE — from
    shadowing the real seat/verdict output (adversarial review finding 1)."""
    if target == "recall-answer" or needs_decider:
        return recall_answer
    return ""


def _turn(raw: str) -> dict:
    """Recover the turn dict from the ScriptAgent wrapper or a bare task.

    A no-dependency phase-0 script receives ``{"input": "<turn>", ...}``; a
    dependent script receives ``{"input_data": "<turn>", "dependencies": {...}}``.
    Handle both keys plus a bare turn dict for direct use.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"task": raw}
    if not isinstance(data, dict):
        return {"task": str(data)}
    # The same payload contract web_searcher unwraps (_helpers).
    inner = _child_input_value(data)
    if inner is None:
        inner = data
    if isinstance(inner, dict):
        return inner
    if isinstance(inner, str):
        try:
            parsed = json.loads(inner)
            return parsed if isinstance(parsed, dict) else {"task": inner}
        except json.JSONDecodeError:
            return {"task": inner}
    return {"task": ""}


# #182: the gate loads the candidate in a sandbox that holds only the files
# the conversation has seen, so a target that imports a workspace module
# nobody read cannot load. The listing decides what is a workspace module.
_IMPORT_READ_LIMIT = 8


def _listing_relative(path: str, root: str) -> str:
    """``path`` as the listing's root spells it relative (a leading ``./``
    dropped); unchanged when it does not sit under the root."""
    while path.startswith("./"):
        path = path[2:]
    if root and path.startswith(f"{root}/"):
        return path[len(root) + 1 :]
    return path


_MODULE_MAP_HEADER = "Workspace modules and how to import each:"
_MODULE_MAP_LINES = 12
_MODULE_MAP_PATH_CAP = 200
_MODULE_MAP_THIS_FILE = " (this task's file)"
# The seats that write code against the workspace: the build seat (build,
# build-then-tests, fix-led), the tests seat and the re-fix pass.
_MODULE_MAP_SEATS = frozenset({"code-seat", _TESTS_SEAT, "re-fix"})


def _is_test_path(path: str) -> bool:
    base = path.rsplit("/", 1)[-1]
    return (
        base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py"
    )


def _module_of(path: str) -> str:
    """The dotted module a root-relative ``.py`` path names, or "" when it
    names none: every segment (the file's own name without ``.py`` included)
    must be an identifier and not a keyword, so ``dash-name.py`` and
    ``a.b.py`` never get a line, and a root ``__init__.py`` has no module."""
    if not path.endswith(".py") or len(path) > _MODULE_MAP_PATH_CAP:
        return ""
    parts = path[: -len(".py")].split("/")
    if not all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        return ""
    return _dotted_module_name(path)


def _import_is_known(path: str, known: set[str]) -> bool:
    """Whether ``import <module of path>`` is right in the user's project, as
    far as the serve has seen: a root-level file always is; a file in a
    directory only when every directory on its path is a regular package
    whose ``__init__.py`` is in ``known``. A module shadowed by a package of
    the same name (``a.py`` beside ``a/__init__.py``) is not."""
    directories = path.split("/")[:-1]
    for depth in range(1, len(directories) + 1):
        if "/".join([*directories[:depth], "__init__.py"]) not in known:
            return False
    return f"{path[: -len('.py')]}/__init__.py" not in known


def _paths_in_view(context: str, target: str) -> list[str]:
    """Root-relative paths of the files the conversation read or wrote, as
    the gate's sandbox places them. A path that was relative on the wire is
    kept as it is. An absolute one had a root stripped off it: it is kept
    only when the listing's root (rule a) did that and the listing is
    established; every other rule is a guess at the root."""
    raw = _raw_workspace_entries(context)
    entries, rule = _resolve_workspace_entries(context, target)
    root_known = rule == "glob" and _listing_is_established(context)
    paths: list[str] = []
    for (raw_path, _), (path, _) in zip(raw, entries, strict=True):
        if raw_path.startswith("/") and not root_known:
            continue
        paths.append(path)
    return paths


def _paths_in_complete_listing(context: str) -> list[str]:
    """Paths of the latest listing, relative to its root; none when the
    listing is missing, cut off, unusable or not established."""
    listing = _latest_glob_listing(context)
    if listing is None or not _listing_is_established(context):
        return []
    root = _companion_root(context)
    return [_listing_relative(path, root) for path in listing.paths]


def module_map_block(target: str, context: str) -> str:
    """How each workspace file is imported, or "" when there is nothing true
    to say (#119). One header line, then ``<path> -> from <module> import
    <names>`` per file, at most twelve: the turn's target first, then the
    files in view, then the files a complete listing shows, each once, test
    files left out. A line is a claim to the model, so a file is listed only
    when the serve knows the import is right (see ``_import_is_known``); no
    block when the target is not a ``.py`` file, nor when the listing's own
    root is a package (the real root is then unknown). The target line is
    left out for a test file. The wording was measured on the seat, because
    ``import X`` on the target's line made the test-writer drop the import
    altogether; see docs/plans/2026-11-28-module-map/README.md before
    changing it."""
    shown = _listing_relative(target, "")
    if not shown.endswith(".py"):
        return ""
    listed = _paths_in_complete_listing(context)
    if "__init__.py" in listed:
        return ""
    in_view = _paths_in_view(context, target)
    known = set(in_view) | set(listed)
    lines: list[str] = []
    seen: set[str] = set()
    candidates = [(shown, True)] + [(p, False) for p in [*in_view, *listed]]
    for path, is_target in candidates:
        module = _module_of(path)
        if len(lines) == _MODULE_MAP_LINES:
            break
        if not module or path in seen or _is_test_path(path):
            continue
        if not _import_is_known(path, known):
            continue
        seen.add(path)
        note = _MODULE_MAP_THIS_FILE if is_target else ""
        names = "the names you test" if is_target else "names"
        lines.append(f"  {path}{note} -> from {module} import <{names}>")
    return "\n".join([_MODULE_MAP_HEADER, *lines]) if lines else ""


def _module_map_section(target: str, file: str, conversation: str, context: str) -> str:
    """The block and the blank line that follows it, ready to sit before the
    request marker: "" for a pass whose seat does not write code, and when
    there is no conversation (no marker to sit before) or nothing to say."""
    if not conversation or target not in _MODULE_MAP_SEATS:
        return ""
    block = module_map_block(file, context)
    return f"{block}\n\n" if block else ""


def _module_file(parts: list[str], shown: set[str]) -> str:
    """The listed file the dotted module ``parts`` names, ``a/b.py`` or
    ``a/b/__init__.py``; ``""`` when the listing shows neither. A package
    wins over a module of the same name, as Python resolves it."""
    base = "/".join(parts)
    candidates = [f"{base}/__init__.py", f"{base}.py"] if base else ["__init__.py"]
    return next((path for path in candidates if path in shown), "")


def _statement_files(module: list[str], names: list[str], shown: set[str]) -> list[str]:
    """The listed files one import needs, package ``__init__`` files first.

    ``from a.b import c``: ``a/__init__.py``, ``a/b.py`` (or its
    ``__init__.py``), and ``a/b/c.py`` when ``c`` is a listed submodule.
    The packages are listed only when the statement reaches a listed
    module: ``import a.missing`` names nothing the workspace has."""
    packages = [
        init
        for depth in range(1, len(module))
        if (init := f"{'/'.join(module[:depth])}/__init__.py") in shown
    ]
    submodules = [_module_file([*module, name], shown) for name in names]
    found = [path for path in [_module_file(module, shown), *submodules] if path]
    return [*packages, *found] if found else []


def _top_level_imports(body: str) -> list[ast.Import | ast.ImportFrom]:
    """The top-level import statements of ``body``; none when it does not
    parse (a leading byte order mark is dropped first)."""
    try:
        tree = ast.parse(body.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    return [
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    ]


def _target_imports(
    body: str, target_dir: list[str]
) -> list[tuple[list[str], list[str]]]:
    """(module parts, imported names) for each top-level import of ``body``,
    relative ones resolved against ``target_dir``."""
    found: list[tuple[list[str], list[str]]] = []
    for node in _top_level_imports(body):
        if isinstance(node, ast.Import):
            found.extend((alias.name.split("."), []) for alias in node.names)
            continue
        module = node.module.split(".") if node.module else []
        up = max(node.level - 1, 0)
        if up > len(target_dir):
            continue
        if node.level:
            module = [*target_dir[: len(target_dir) - up], *module]
        names = [alias.name for alias in node.names if alias.name != "*"]
        found.append((module, names))
    return found


def _imports_beyond_stdlib(body: str) -> bool:
    """Whether ``body`` has a top-level import that is not standard library:
    a relative import, or a top-level name outside ``sys.stdlib_module_names``
    (``__future__`` is in it)."""
    for node in _top_level_imports(body):
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if not node.level else []
            if node.level:
                return True
        else:
            names = [alias.name for alias in node.names]
        if any(name.split(".")[0] not in sys.stdlib_module_names for name in names):
            return True
    return False


# The latest block (read, wrote, or a variant of either) for a path is what
# the conversation currently shows of it; a variant is not a body.
_ANY_FILE_HEADER_RE = re.compile(
    r"^assistant: \[(?:wrote|read) ([^\]]+?)"
    r"( \((?:truncated|failed|oversize|over-budget)\))?\]",
    re.MULTILINE,
)


def _target_body(context: str, wanted: str, root: str) -> str:
    """The body of ``wanted`` as the latest block of it shows, or ``""``
    when the latest block is a failed, cut or oversize read (an older
    complete body is stale then)."""
    variants = [
        variant
        for path, variant in _ANY_FILE_HEADER_RE.findall(context)
        if _is_that_path(path, wanted, root)
    ]
    if not variants or variants[-1]:
        return ""
    bodies = [
        body
        for path, body in _raw_workspace_entries(context)
        if _is_that_path(path, wanted, root)
    ]
    return bodies[-1] if bodies else ""


def _import_listing_stem(context: str, target: str, wants_tests: bool = False) -> str:
    """The glob to request so the target's imports can be placed: asked only
    when the target's read is in view, the conversation holds no listing at
    all (one attempt, whatever it returned), and the target imports
    something that is not standard library.

    ``wants_tests``: the same listing is also how the target's own test
    file is found, which an edit's gate runs against the candidate. It then
    asks for the listing for any non-empty target, unless a test file for
    the target is already in view. Set for an edit that is not fix-led: a
    fix-led turn keeps its own read of the test file (rung 1.5) and its
    run after the write."""
    if not target.endswith(".py") or _latest_glob_listing(context) is not None:
        return ""
    body = _target_body(context, _listing_relative(target, ""), "")
    if _imports_beyond_stdlib(body):
        return _UNNAMED_BUILD_GLOB_STEM
    if wants_tests and body and not _test_file_in_view(context, target):
        return _UNNAMED_BUILD_GLOB_STEM
    return ""


def _test_file_in_view(context: str, target: str) -> bool:
    """Whether ``test_<stem>.py`` of ``target`` is already in the
    conversation in full, wherever it sits."""
    name = f"test_{target.rsplit('/', 1)[-1]}"
    return any(
        not variant and path.rsplit("/", 1)[-1] == name
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
    )


def _workspace_import_reads(context: str, target: str) -> list[str]:
    """The workspace files ``target`` imports at top level that nobody has
    read yet, in order of appearance, at most ``_IMPORT_READ_LIMIT`` (#182).

    Only a complete listing decides what is a workspace module; with no
    listing, an unusable or a cut one, or a target the listing does not
    show or whose read is not in view in full, nothing is requested. One
    level: the imported modules' own imports are not followed. The bound
    is taken over the ordered candidates before the seen ones are dropped,
    so a later pass never reaches past it."""
    listing = _latest_glob_listing(context)
    if listing is None or listing.truncated or _listing_is_unusable(context):
        return []
    root = _companion_root(context)
    shown = {_listing_relative(path, root) for path in listing.paths}
    wanted = _listing_relative(target, root)
    body = _target_body(context, wanted, root)
    if not wanted.endswith(".py") or wanted not in shown or not body:
        return []
    candidates: list[str] = []
    for module, names in _target_imports(body, wanted.split("/")[:-1]):
        for path in _statement_files(module, names, shown):
            if path != wanted and path not in candidates:
                candidates.append(path)
    # a write the rendering could not show (#84) exists but is not in view
    seen = [
        path
        for path, variant in _VISIBLE_HEADER_RE.findall(context)
        if variant != " (over-budget)"
    ] + [path for path, _, _ in _READ_ATTEMPT_RE.findall(context)]
    return [
        path
        for path in candidates[:_IMPORT_READ_LIMIT]
        if not any(_is_that_path(done, path, root) for done in seen)
    ]


def _with_import_reads(context: str, target: str, needs_files: list[str]) -> list[str]:
    """``needs_files`` with the target's workspace imports added (#182)."""
    return [
        *needs_files,
        *(
            path
            for path in _workspace_import_reads(context, target)
            if path not in needs_files
        ),
    ]


def _with_companion_read(
    context: str, tests_file: str, read_paths: list[str], needs_files: list[str]
) -> tuple[list[str], str]:
    """(needs_files with the companion test read added, refusal reason).

    #123: the test file the ask names is read beside the source, or the
    whole turn refuses (see _companion_test_read)."""
    test_read, read_failed = _companion_test_read(context, tests_file, read_paths)
    return ([] if read_failed else [*needs_files, *test_read]), read_failed


def _discover_and_read(
    task: str,
    context: str,
    tests_primary: bool,
    has_build_signal: bool,
    named_file: str,
    named_basename: str,
    explain_stems: list[str] | None = None,
    self_reference: bool = False,
    tests_file: str = "",
    read_paths: list[str] | None = None,
) -> tuple[str, str, str, str, list[str], str, list[str]]:
    """The discover -> read seam (issue #83) plus rung 1.5's target-test read
    batched into the same round: (named_file, named_basename, needs_glob,
    glob_failed, needs_files, read_failed, needs_self_files). A glob MATCH
    renames the turn's file; the target-test read never causes a refusal on
    its own. ``needs_self_files`` (#144) is only ever set by the explain-
    discovery branch — the build seam never self-reads.

    ``explain_stems``, when non-empty, takes the explain-discovery branch
    (glob->read grounded-explain, WS-3 slice 1) instead — the caller only
    passes stems for an is_explain turn with no named file, so this and the
    build discover -> read seam below never cross (isolation)."""
    if explain_stems:
        return _explain_discover(context, explain_stems, self_reference)
    needs_glob, glob_file, glob_failed = _discovery(
        task, context, tests_primary, has_build_signal, named_file, tests_file
    )
    if glob_file:
        # issue #83 discovery MATCH step: the single candidate is the turn's
        # named file — the EXISTING read seam takes over (invisible -> one
        # read request; visible -> the seat builds against the right dest).
        named_file = glob_file
        named_basename = glob_file.rsplit("/", 1)[-1]
    needs_files, read_failed = _files_to_request(
        task, context, tests_primary, has_build_signal, glob_file
    )
    if tests_file and not (needs_glob or glob_failed or read_failed):
        needs_files, read_failed = _with_companion_read(
            context, tests_file, read_paths or [], needs_files
        )
    if not (needs_glob or glob_failed or read_failed):
        # #182: any turn that gates code against an existing target needs
        # the target's workspace imports in the sandbox.
        needs_glob = _import_listing_stem(
            context,
            named_file,
            wants_tests=not tests_primary and not _FIX_VERB_RE.match(task),
        )
        if not needs_glob:
            needs_files = _with_import_reads(context, named_file, needs_files)
    if not read_failed:
        # rung 1.5 (convergent-fix design): batched into the same read round
        # as the target-file request above, never refusing on its own.
        target_test = _target_test_file(
            task, named_basename, context, tests_primary, read_paths, named_file
        )
        if target_test and target_test not in needs_files:
            needs_files = [*needs_files, target_test]
    return (
        named_file,
        named_basename,
        needs_glob,
        glob_failed,
        needs_files,
        read_failed,
        [],
    )


def _strip_truncated_glob_block(conversation: str) -> str:
    """Remove EVERY truncated ``[globbed ...]`` block from the conversation
    text before dispatch_input composes it into a seat prompt (issue #148
    BLOCKER 2; round 2 review minor 1: every block, not only the latest).

    ``_discovery``/``_explain_discover`` already refuse to GROUND a routing
    decision on a truncated listing (via ``_latest_glob_listing``), but on
    the bare-symbol explain-discovery fall-through (zero candidates, target
    ``explainer``, no named file) the raw block was still riding along in
    dispatch_input's generic conversation composition. ``explainer.yaml``
    carries no grounding instruction, so handing it a truncated listing —
    often containing the fully-named file — is exactly the coin-flip ground
    the routing refusal exists to prevent; the invariant has to hold at the
    seat's actual prompt, not just at the router. A stale EARLIER truncated
    block (round 2 review minor 1) is the same hazard even when the LATEST
    block happens to be complete — routing only ever reads the latest
    block, but dispatch_input still carries the whole conversation, so
    every truncated block gets stripped, not just the one routing looked
    at.

    Mirrors ``_latest_glob_listing``'s own scan exactly (column-0
    ``"assistant: [globbed "`` header, two-space-indented body) so the
    strip is deterministic and header-anchored, never a text-search
    heuristic. A complete (non-truncated) listing — a genuine no-match — is
    left untouched; only the truncated marker triggers a strip.
    """
    lines = _column_lines(conversation)
    index = 0
    while index < len(lines):
        header = lines[index]
        is_truncated_block = (
            header.startswith("assistant: [globbed ")
            # #121 (review round 1 finding 1, binding design resolution 8):
            # a truncated grep block is the same coin-flip hazard in a
            # free seat prompt as a truncated listing.
            or header.startswith("assistant: [grepped ")
        ) and header.endswith(" (truncated)]")
        if not is_truncated_block:
            index += 1
            continue
        end = index + 1
        while end < len(lines) and lines[end].startswith("  "):
            end += 1
        del lines[index:end]
    return "\n".join(lines)


def _is_tests_primary(task: str, named_basename: str) -> bool:
    """Whether the ask is about tests: the phrase, or a named test file."""
    return bool(_TESTS_PRIMARY_RE.search(task)) or named_basename.startswith("test_")


# The routes a build-then-tests turn passes through: discovery, reads, build.
_COMPANION_ROUTES = frozenset({"need-glob", "need-files", "code-seat"})


def _deliverable_file(
    target: str, named_file: str, named_basename: str, glob_failed: str
) -> str:
    """The destination the turn carries as its ``file``."""
    if target == _TESTS_SEAT:
        if named_basename.startswith("test_"):
            return named_file
        if named_basename:
            return f"test_{named_basename}"
        return "test_solution.py"
    if glob_failed:
        # issue #182 slice D (doctrine 11): a genuine refusal must never
        # carry a solution.py destination, even inertly — the harm this
        # closes is a MINTED file, so the field itself stays empty on a
        # refusal rather than merely being unused downstream (build is
        # already False here, so nothing was ever going to write it, but
        # the decision must say so on its face).
        return named_file
    return named_file or "solution.py"


def main() -> None:
    turn = _turn(sys.stdin.read().strip())
    task = str(turn.get("task", "")).strip()
    # Review round 3 blocker: this used to be widened with a third clause for
    # recap phrasings, guarded only by _BUILD_RE — which misses past-tense
    # build verbs by construction, so an unanchored _MAYBE_RECAP_RE dragged
    # 29 non-recap turns (tests-seat builds, bare-symbol explain discovery,
    # eleven action turns) onto the explain path. is_explain now reverts to
    # origin/main's exact behavior; _recap_route no longer needs it widened
    # (see its docstring) because the recap regexes are anchored and
    # self-sufficient.
    is_explain = any(marker in task.lower() for marker in _EXPLAIN_MARKERS) or bool(
        _INTERROGATIVE_RE.match(task)
    )
    named_file = turn.get("file") or _extract_file(task)
    has_build_signal = bool(named_file) or bool(_BUILD_RE.search(task))

    named_basename = named_file.rsplit("/", 1)[-1] if named_file else ""
    tests_file = _tests_companion_file(task)
    tests_primary = _is_tests_primary(task, named_basename) and not tests_file
    # Review round 2 new blocker 2: whether THIS turn carried a build ask at
    # all — threaded to emit so a read/glob refusal can mint a build-scoped
    # ledger entry only when it actually answers one. has_build_signal alone
    # under-counts: "tests for the storage module" is tests_primary (a build
    # ask) but names no file and contains no _BUILD_RE verb.
    #
    # Review round 3 minor: has_build_signal alone OVER-counts too — a named
    # file on an explain turn ("explain what foo.py does") or an incidental
    # _BUILD_RE token used as an ordinary noun ("explain the code you
    # wrote", "code" matching \bcode\b) sets has_build_signal without the
    # turn ever asking for a build. Narrow to False on an explain turn
    # unless it's ALSO led by a fix verb (a fix-verb-led turn is never
    # is_explain by construction — the two vocabularies don't overlap — so
    # this only documents the invariant rather than changing behavior).
    is_build_ask = (has_build_signal or tests_primary) and (
        not is_explain or bool(_FIX_VERB_RE.match(task))
    )

    # Interrogatives and turns LED by an explain marker stay explain turns;
    # a trailing marker ("run the tests and tell me what failed") does not
    # suppress the imperative run — the verdict IS the telling.
    is_interrogative = bool(_INTERROGATIVE_RE.match(task))
    leading_explain = task.lower().startswith(_EXPLAIN_MARKERS)
    run_signal = (
        not is_interrogative
        and not leading_explain
        and not _BUILD_RE.search(task)
        and not _EXISTING_RE.search(task)
        and bool(_read_ask(task).command)
    )
    conversation_raw = str(turn.get("context", ""))

    # #82 deep recall: an ordinal-recall query resolves deterministically over
    # the caller's chronological ledger. A non-grounded case (nothing shipped,
    # etc.) routes to the honest recall-answer instead of the guessing seat.
    named_file, named_basename, is_recall_answer, recall_answer, defer_recall = (
        _recall_route(
            task, turn, conversation_raw, is_explain, named_file, named_basename
        )
    )

    # #134 memory interrogative: a bare "did you.../have you..." turn the
    # ordinal-recall detectors above did not already resolve is answered
    # deterministically from the immediately preceding ask's outcome, on the
    # SAME recall-answer emit path — never the free explain seat.
    if not is_recall_answer and not defer_recall:
        is_memory_answer, memory_answer = _memory_interrogative_route(
            task, turn, is_explain, named_file
        )
        if is_memory_answer:
            is_recall_answer, recall_answer = True, memory_answer

    # Review round 1 blocker 3 (widened round 2, anchored round 3): a
    # recap-shaped turn ("what have we built so far?", "list everything you
    # made") is answered from the deterministic ledger recap, on its own
    # tight structural floor (never the loose defer_recall extension). A
    # fuzzy recap phrasing the floor doesn't resolve defers to the guarded
    # decider (defer_recap), with the answer precomputed so the decider's
    # recap vote always has something to route to. Gates on the anchored
    # regexes alone, not the global is_explain (round 3 blocker — see
    # _recap_route's docstring).
    defer_recap = False
    if not is_recall_answer and not defer_recall:
        is_recap_answer, recap_answer, defer_recap = _recap_route(
            task, turn, named_file
        )
        if is_recap_answer:
            is_recall_answer, recall_answer = True, recap_answer
        elif defer_recap:
            recall_answer = recap_answer

    # Grounded explain (docs/plans/2026-07-12-grounded-explain-design.md): a
    # real named-file target gates on _visibility of the SAME wire the
    # read/run seams already trust — never free text, so a forged [wrote
    # ...] line in the user's own task prose cannot flip the gate (spoof-
    # probe requirement). Conceptual explains (no named_file) never gate.
    explain_ungrounded = False
    explain_attempted: dict[str, str] = {}
    if is_explain and named_file:
        explain_visible, explain_attempted = _visibility(conversation_raw)
        explain_ungrounded = named_basename not in explain_visible

    # #144 serve-native self-reference, named-file leg (pre-flight finding
    # 6, narrowed): an explain naming the EXACT serve-owned path self-reads
    # directly — full-path keyed (finding 2), so a workspace basename twin
    # neither satisfies nor poisons it. A bare basename stays on today's
    # path: the user could mean a workspace twin, and the honest refusal
    # already names the remedy.
    needs_self_files: list[str] = []
    self_reference = bool(turn.get("self_reference"))
    self_label = (
        _self_named_label(named_file)
        if (self_reference and is_explain and named_file)
        else ""
    )
    if self_label:
        named_file, named_basename = self_label, self_label.rsplit("/", 1)[-1]
        self_reads, self_read_failed = _self_read_request(
            self_label, conversation_raw
        )
        if self_reads:
            explain_ungrounded = False
            needs_self_files = self_reads
        elif self_read_failed:
            explain_ungrounded = True
            explain_attempted[named_basename] = self_read_failed.split(": ", 1)[-1]
        else:
            explain_ungrounded = False

    # Chained fix-execution: a fix-intent turn whose gated build already
    # shipped its write THIS turn chains into the run seam. wrote_path is
    # structural (the caller derives it from post-boundary write tool_calls,
    # never from context text — forged [wrote] lines cannot set it).
    wrote_path = str(turn.get("wrote_path", ""))
    fix_chain = bool(wrote_path) and bool(_FIX_VERB_RE.match(task))

    # Rung 2 (convergent-fix design): write_count is structural (the
    # caller's post-boundary write tool_call count); run_count is read from
    # the rendered [ran ...] blocks the SAME way has_run_block is — never
    # from raw text. needs_another_run means a write this turn (the fix's
    # own, or the re-fix's) has no run of its own yet; has_refixed is the
    # one-round bound (the re-fix already shipped its write this turn).
    write_count = int(turn.get("write_count", 0) or 0)
    run_count = len(_RAN_HEADER_RE.findall(conversation_raw))
    needs_another_run = fix_chain and run_count < write_count
    has_refixed = write_count >= 2
    failure_shape = (
        _failure_shape(conversation_raw, wrote_path)
        if fix_chain and not needs_another_run and run_count >= 1
        else ""
    )

    # #182: an unevidenced localized red run first reads the failing test
    # files the conversation never showed (one round, each file once)
    refix_reads = (
        _refix_reads(conversation_raw, wrote_path)
        if failure_shape == "unevidenced" and not has_refixed
        else []
    )

    # glob->read grounded-explain (WS-3 slice 1): a bare-symbol explain turn
    # (is_explain, no named file) resolves candidate stems for one glob->read
    # discovery round — the mechanism this intercepts is exactly today's
    # conceptual-explain speculation, so it is gated OFF the higher-priority
    # signals that already resolve the turn honestly or structurally
    # (run_signal, fix_chain, is_recall_answer, defer_recall — each already
    # produces its own correct outcome; letting explain-discovery ALSO set
    # needs_glob there would leak a stray glob request ahead of that outcome
    # at emit's seam-priority check) and off memory-shaped "did/have you"
    # questions, a distinct category classify already recognizes.
    explain_stems = (
        _explain_stems(task)
        if (
            is_explain
            and not named_file
            and not run_signal
            and not fix_chain
            and not is_recall_answer
            and not defer_recall
            and not defer_recap
            and not _MEMORY_INTERROGATIVE_RE.match(task)
        )
        else []
    )

    needs_glob = glob_failed = ""
    needs_files: list[str] = []
    read_failed = ""
    if (not is_explain and not run_signal and not fix_chain) or explain_stems:
        (
            named_file,
            named_basename,
            needs_glob,
            glob_failed,
            needs_files,
            read_failed,
            needs_self_files,
        ) = _discover_and_read(
            task,
            conversation_raw,
            tests_primary,
            has_build_signal,
            named_file,
            named_basename,
            explain_stems=explain_stems,
            self_reference=self_reference,
            tests_file=tests_file,
            read_paths=[
                str(path)
                for path in (turn.get("read_paths") or [])
                if isinstance(path, str)
            ],
        )
    # #121 content-grep: fires only when the whole explain-discovery fell
    # through (no candidates, no signals) — the conceptual residue.
    needs_grep = ""
    defer_pick = False
    pick_input = ""
    pick_menu: dict[str, str] = {}
    grep_names: list[str] = []
    grep_hedge = False
    if (
        explain_stems
        and not named_file
        and not needs_glob
        and not glob_failed
        and not needs_files
        and not read_failed
        and not needs_self_files
    ):
        turn_reads = [
            str(path)
            for path in (turn.get("read_paths") or [])
            if isinstance(path, str) and path
        ]
        phase = _grep_phase(
            conversation_raw, task, explain_stems, self_reference, turn_reads
        )
        needs_grep = phase.needs_grep
        defer_pick = phase.defer_pick
        pick_input = phase.pick_input
        pick_menu = phase.pick_menu
        if phase.read_failed:
            read_failed = phase.read_failed
        if phase.grounded_file and phase.not_grounded_reason:
            # AST confirmation failed: the read content does not define
            # the attributed identifiers — refuse, never ground a forgery.
            named_file = phase.grounded_file
            named_basename = named_file.rsplit("/", 1)[-1]
            explain_ungrounded = True
            explain_attempted[named_basename] = phase.not_grounded_reason
        elif phase.grounded_file:
            named_file = phase.grounded_file
            named_basename = named_file.rsplit("/", 1)[-1]
            grep_names = phase.grounded_names
            grep_hedge = phase.hedge

    if refix_reads:
        needs_files = refix_reads

    bundle = _SignalBundle(
        is_explain=is_explain,
        explain_ungrounded=explain_ungrounded,
        run_signal=run_signal,
        fix_chain=fix_chain,
        needs_another_run=needs_another_run,
        has_refixed=has_refixed,
        failure_shape=failure_shape,
        needs_glob=needs_glob,
        glob_failed=glob_failed,
        needs_files=needs_files,
        read_failed=read_failed,
        needs_self_files=needs_self_files,
        needs_grep=needs_grep,
        defer_pick=defer_pick,
        tests_primary=tests_primary,
        tests_companion=bool(tests_file),
        has_build_signal=has_build_signal,
        kind_hint=str(turn.get("kind", "python_module")),
        is_recall_answer=is_recall_answer,
        defer_recall=defer_recall,
        defer_recap=defer_recap,
    )
    decision = _advance(bundle)
    target, kind, build, needs_decider = (
        decision.target,
        decision.kind,
        decision.build,
        decision.needs_decider,
    )
    chain, step_index = decision.chain, decision.step_index
    recall_answer = _valid_recall_answer(recall_answer, target, needs_decider)
    # needs_run mirrors the routing decision itself (rather than the old
    # pre-route "wants_run and not has_run_block" guess) so a SECOND
    # need-run round — the re-fix's write awaiting its own run — reissues
    # the same closed-template command instead of going silently empty.
    needs_run = _run_test_command(task) if target == "need-run" else ""
    # grounded-explain design: the target named in an explain turn with no
    # visible build or read on the wire — emit.py composes the honest
    # message from it; empty for every other routing decision.
    not_grounded = named_file if target == "not-grounded" else ""
    # minor 3 (review round 1): when a PRIOR turn already attempted (and
    # failed) to read this exact target — recorded in explain_attempted
    # from the SAME _visibility scan the gate above used — emit composes a
    # message that states the recorded reason instead of suggesting the
    # exact action that just failed ("ask me to read it").
    not_grounded_reason = (
        explain_attempted.get(named_basename, "") if target == "not-grounded" else ""
    )

    file = _deliverable_file(target, named_file, named_basename, glob_failed)

    # Rung-1 conversation memory: context composes into dispatch_input behind
    # the deterministic marker (generation seats resolve referents; verifier
    # seats strip back to the clean turn at the marker). Routing above reads
    # the task ALONE — a past build request must not re-trigger a build.
    # The ask is the user's text: its later lines are embedded two spaces in
    # so none of it sits at column 0, where readers find serve lines (#84
    # second review B-B); a one-line ask is unchanged.
    asked = _embed_ask(task)
    dispatch_input = asked or str(turn.get("dispatch_input", ""))
    conversation = str(turn.get("context", "")).strip()
    if target == _EXPLAIN_SEAT and not named_file:
        # issue #148 BLOCKER 2: the bare-symbol explain-discovery fall-
        # through (candidates == [], often because the listing was
        # truncated) dispatches to explainer.yaml, a cheap seat with no
        # grounding instruction — strip a truncated glob block out of the
        # conversation before it becomes that seat's prompt. A complete
        # listing (a genuine no-match) is left exactly as before. The
        # grounded case (named_file set) is untouched — it already carries
        # its own explicit "do not guess" instruction, and its own glob
        # round can never itself be truncated (a truncated listing never
        # yields a single named-after candidate, see
        # _explain_glob_candidates).
        conversation = _strip_truncated_glob_block(conversation)
    # #119: a seat that writes code is told how each workspace file is
    # imported. The block sits between the conversation and the request
    # marker behind a column-0 header, so no block reader takes its lines
    # for a body or a listing and the requirement after the marker is
    # unchanged. No conversation means no marker to sit before.
    map_section = _module_map_section(target, file, conversation, conversation_raw)
    # #84: a build routed to a file the ask does not name (discovery) tells
    # the gate which file it writes, in one serve-authored column-0 line
    if target == "code-seat" and file not in ("", "solution.py"):
        if file != _extract_file(task):
            map_section = f"{_ROUTED_FILE_PREFIX}{file}\n\n{map_section}"
    if conversation:
        dispatch_input = (
            f"Conversation so far:\n{conversation}\n\n{map_section}"
            f"Current request: {dispatch_input}"
        )
    if target == "run-command":
        # the select node reads the ask alone, never the conversation
        dispatch_input = asked
    elif target == "run-verdict":
        # The verdict derives from the run block alone. The raw task is
        # multiline user text appended AFTER the context — a forged
        # column-0 [ran ...] block in it would win the latest-block scan
        # and fabricate a verdict (independent review, 2026-07-10).
        dispatch_input = conversation
    elif target == "re-fix":
        # Rung 2 (convergent-fix design): the re-fix producer needs the
        # fix pass's prior code alongside the conversation (which already
        # carries the failure report and, when rung 1.5 fired, the visible
        # test) — composed under the shared PRIOR_CODE_MARKER sentinel
        # (mirrors the existing HELD_TESTS_MARKER convention) so
        # refix_gather can split it back out deterministically. The write is
        # model text, embedded like every other (B-B).
        wrote_content = str(turn.get("wrote_content", ""))
        dispatch_input = (
            f"Conversation so far:\n{conversation}\n\n{map_section}"
            f"{_PRIOR_CODE_MARKER}\n{_embed_block(wrote_content)}\n\n"
            f"Current request: {asked}"
        )
    elif target == _EXPLAIN_SEAT and named_file:
        # grounded-explain design: named_file present here always means
        # grounded (the ungrounded case routes to "not-grounded" above) —
        # point the seat AT the target's real wire content and instruct it
        # to explain that, not to recall or guess. A serve-owned label
        # (#144) selects its body by EXACT path (pre-flight finding 2): a
        # later workspace basename twin must never win the last-wins scan
        # and get quoted under the serve-owned header.
        if (self_reference and named_file in _self_labels()) or grep_names:
            block_body = _visible_path_body(conversation_raw, named_file)
        else:
            block_body = _visible_target_body(conversation_raw, named_basename)
        dispatch_input = (
            f"Conversation so far:\n{conversation}\n\n"
            f"The actual current content of {named_file}:\n{block_body}\n\n"
            f"Current request: {asked}\n\n"
            f"Explain {named_file}'s ACTUAL content shown above — do not "
            "guess or invent behavior it does not have."
        )
        if grep_names:
            # #121: attribution names the AST-confirmed definitions the
            # content search grounded on; the hedge is the fixed sentence
            # (design resolution 3), never seat discretion.
            dispatch_input += (
                "\n\nThe grounding was found by content search: "
                f"{named_file} defines {', '.join(grep_names)}."
            )
            if grep_hedge:
                dispatch_input += f"\n\n{_GREP_HEDGE}"

    # #123: only a build route carries the destination; an explain or recall
    # decision never does.
    carries_tests_file = bool(
        tests_file and not is_explain and target in _COMPANION_ROUTES
    )
    print(
        json.dumps(
            {
                "target": target,
                "kind": kind,
                "file": file,
                "task": task,
                "dispatch_input": dispatch_input,
                "build": build,
                "needs_decider": needs_decider,
                "needs_files": needs_files,
                "read_failed": read_failed,
                "needs_run": needs_run,
                "needs_glob": needs_glob,
                "glob_failed": glob_failed,
                "needs_self_files": needs_self_files,
                "needs_grep": needs_grep,
                "defer_pick": defer_pick,
                "pick_input": pick_input,
                "pick_menu": pick_menu,
                "not_grounded": not_grounded,
                "not_grounded_reason": not_grounded_reason,
                "recall_answer": recall_answer,
                "is_build_ask": is_build_ask,
                "chain": chain,
                "step_index": step_index,
                # #123: only a build-then-tests ask carries the key, so
                # every other decision is unchanged.
                **({"tests_file": tests_file} if carries_tests_file else {}),
            }
        )
    )


if __name__ == "__main__":
    main()
