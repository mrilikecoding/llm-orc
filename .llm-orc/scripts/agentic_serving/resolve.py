#!/usr/bin/env python3
"""Serving resolve node — merge classify + the guarded decider into routing.

The final routing decision the ``seat`` dispatches on. When ``classify`` resolved
the turn structurally (``needs_decider: false``) its decision passes through
unchanged and the model-backed ``decide`` node never ran. When classify deferred
(``needs_decider: true``), resolve reads the decider's bounded target and derives
build/kind deterministically — the model only classifies into the closed seat
set, so the control decision stays deterministic (ADR-046 §1; determinism-over-
carve-outs). An out-of-set decider output leaves ``target`` empty so the dispatch
node fails deterministically rather than guessing a default seat.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from llm_orc.core.serving.shape_catalog import shape_catalog

# The closed seat set the decider chooses from, and the build/kind each implies.
# These are the semantic intents (code vs prose), not the serving shape.
_DERIVED = {
    "code-seat": ("python_module", True),
    "explainer": ("explanation", False),
    "tests-seat": ("python_tests", True),
}
# #82 detection layer 2: the decider's recall vote is not a seat (no _DERIVED
# entry); it routes to the recall-answer shape carrying classify's pre-computed
# honest message. Recognized by the decider, handled specially in main().
_RECALL_TARGET = "recall"
# Review round 2 new blocker 1/3: the recap floor's own decider-extension
# vote, mirroring _RECALL_TARGET exactly — a DIFFERENT semantic ("list
# everything built" vs "which thing was built first"), so a distinct token,
# but the SAME structural handling: routes to the recall-answer shape
# carrying classify's precomputed ledger recap.
_RECAP_TARGET = "recap"
# The intent -> serving shape mapping is now operator-curated (WP-C8): each shape
# declares the intent it ``serves`` and the Shape Catalog derives the map from the
# library, replacing the hardcoded default WP-D8 left here. ``build-gated`` serves
# ``code-seat`` (the accept gate is default-on for build turns; WP-D8 + ADR-048),
# ``explainer`` serves ``explainer``. An intent with no catalog shape passes
# through unchanged, so an unresolved target still fails deterministically at
# dispatch (determinism-over-carve-outs).
_CATALOG_DIR = Path(__file__).resolve().parents[2] / "ensembles" / "agentic-serving"
_JSON_RE = re.compile(r"\{[^{}]*\}")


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
    # through here on a present-but-null value.
    return (dep.get("response") or "") if isinstance(dep, dict) else ""


def _pick_choice(response: str, menu: dict) -> str:
    """The pick node's validated menu choice, or "" (abstain, off-menu,
    or unreadable). Exact token membership only (#121 final-review F10):
    no substring fallback over a dynamic identifier menu."""
    match = _JSON_RE.search(response or "")
    if match:
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            choice = obj.get("pick")
            if isinstance(choice, str) and choice in menu:
                return choice
    return ""


def _decider_target(response: str) -> str:
    """A known seat target from the decider's output, or "" when none resolves.

    Strict first: the first JSON object's ``target`` if it is a known target.
    Fallback: exactly one known token present in the raw text. No token, or an
    ambiguous both-tokens output, resolves to "" (deterministic dispatch fail).
    The recognized set is the seat set plus ``recall`` (#82 detection layer 2)
    and ``recap`` (review round 2 new blocker 1/3).
    """
    recognized = (*_DERIVED, _RECALL_TARGET, _RECAP_TARGET)
    match = _JSON_RE.search(response or "")
    if match:
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            target = obj.get("target")
            if isinstance(target, str) and target in recognized:
                return target
    present = [t for t in recognized if t in (response or "")]
    return present[0] if len(present) == 1 else ""


def main() -> None:
    deps = _deps(sys.stdin.read().strip())
    try:
        classify = json.loads(_response(deps.get("classify", {})))
    except json.JSONDecodeError:
        classify = {}
    if not isinstance(classify, dict):
        classify = {}

    file = classify.get("file", "solution.py")
    dispatch_input = classify.get("dispatch_input", "")
    needs_files = classify.get("needs_files", [])
    if not isinstance(needs_files, list):
        needs_files = []
    read_failed = str(classify.get("read_failed", ""))
    needs_run = str(classify.get("needs_run", ""))
    needs_glob = str(classify.get("needs_glob", ""))
    glob_failed = str(classify.get("glob_failed", ""))
    # #144 serve-native self-reference: rides the routing decision like
    # every seam field.
    needs_self_files = classify.get("needs_self_files", [])
    if not isinstance(needs_self_files, list):
        needs_self_files = []
    # #121 content-grep: the grep round rides the routing decision; the
    # deferred menu pick is resolved below after the decider merge.
    needs_grep = str(classify.get("needs_grep", ""))
    pick_menu = classify.get("pick_menu", {})
    if not isinstance(pick_menu, dict):
        pick_menu = {}
    not_grounded = str(classify.get("not_grounded", ""))
    not_grounded_reason = str(classify.get("not_grounded_reason", ""))
    recall_answer = str(classify.get("recall_answer", ""))
    # Review round 2 new blocker 2: pass through unchanged — emit selects
    # the build-scoped vs plain refused prefix from this.
    is_build_ask = bool(classify.get("is_build_ask", False))
    tests_file = str(classify.get("tests_file", ""))

    if classify.get("needs_decider"):
        target = _decider_target(_response(deps.get("decide", {})))
        if target in (_RECALL_TARGET, _RECAP_TARGET) and recall_answer:
            # #82 detection layer 2 (recap: review round 2 new blocker 1/3):
            # the model confirmed recall/recap and classify pre-computed the
            # honest answer. Route to the recall-answer shape and keep the
            # message — selection was already structural.
            target, kind, build = "recall-answer", "recall", False
        else:
            if target in (_RECALL_TARGET, _RECAP_TARGET):
                # finding 5: a recall/recap vote with no pre-computed message
                # (the decider mis-fired on a non-deferred turn) is not
                # actionable — fall back to the explainer, never a
                # degenerate empty recall shape. classify's precompute makes
                # this unreachable for a genuinely deferred turn (defer_recall/
                # defer_recap always set recall_answer), so this only
                # protects against a misfire on an unrelated ambiguous turn.
                target = "explainer"
            kind, build = _DERIVED.get(target, ("", False))
            # A non-recall/recap outcome on a deferred turn: drop the
            # pre-computed message so emit (which fires on its presence)
            # does not shadow the seat's real output.
            recall_answer = ""
    else:
        target = classify.get("target", "")
        kind = classify.get("kind", "")
        build = bool(classify.get("build", False))

    # #121: a valid closed-menu pick upgrades the fail-open explainer
    # target to the read of the picked definition-site file. EXACT token
    # membership only — never _decider_target's substring fallback (a
    # response naming off-menu `_recall_ledger` must not substring-hit an
    # on-menu `_recall` and silently pick a different identifier). A
    # `.llm-orc`-rooted def-site rides the #144 native seam (a client
    # read would re-open the wire-normalizer gutting hole). Off-menu,
    # abstain, or an unreadable response leaves the conceptual explainer.
    picked = ""
    if bool(classify.get("defer_pick")) and pick_menu:
        picked = _pick_choice(_response(deps.get("pick", {})), pick_menu)
        if picked:
            def_file = str(pick_menu[picked])
            if def_file.startswith(".llm-orc/"):
                needs_self_files = [def_file]
                target, kind, build = "need-self-files", "need_self_files", False
            else:
                needs_files = [def_file]
                target, kind, build = "need-files", "need_files", False

    # Map the semantic intent to the serving shape the seat dispatches, from the
    # operator-curated Shape Catalog (WP-C8). An intent with no registered shape
    # passes through unchanged (empty/unknown still fails deterministically).
    catalog = shape_catalog(_CATALOG_DIR)
    shape_target = catalog.get(target, target)

    print(
        json.dumps(
            {
                "target": shape_target,
                "kind": kind,
                "file": file,
                "dispatch_input": dispatch_input,
                "build": build,
                "needs_files": needs_files,
                "read_failed": read_failed,
                "needs_run": needs_run,
                "needs_glob": needs_glob,
                "glob_failed": glob_failed,
                "needs_self_files": needs_self_files,
                "needs_grep": needs_grep,
                "picked": picked,
                "not_grounded": not_grounded,
                "not_grounded_reason": not_grounded_reason,
                "recall_answer": recall_answer,
                "is_build_ask": is_build_ask,
                # #123: the test file a build-then-tests ask named; absent
                # on every other turn so those decisions are unchanged.
                **({"tests_file": tests_file} if tests_file else {}),
            }
        )
    )


if __name__ == "__main__":
    main()
