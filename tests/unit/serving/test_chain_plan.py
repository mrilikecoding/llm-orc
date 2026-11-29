"""Unit tests for the chain-plan table (WS-3 / issue #120).

``chain_plan.advance`` replaces ``classify._route``/``_fix_chain_route`` — a
flat first-match scan over a declarative ``Step`` table instead of an
if/elif cascade. The routing corpus below pins every table row's happy path
plus the ordering-sensitive edges (docs/plans/2026-07-12-chain-executor-
design.md; the byte-identical migration contract): each expected
``(target, kind, build, needs_decider)`` tuple was captured from a green
parallel run against the (now-deleted) ``classify._route`` before it was
removed, so this suite stays the durable proof the transpose never changed
a routing decision.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
sys.path.insert(0, str(SCRIPTS))

from chain_plan import SignalBundle as _SignalBundle  # type: ignore  # noqa: E402
from chain_plan import advance as _advance  # noqa: E402

_DEFAULTS: dict[str, Any] = {
    "is_explain": False,
    "explain_ungrounded": False,
    "run_signal": False,
    "fix_chain": False,
    "has_run_block": False,
    "needs_another_run": False,
    "has_refixed": False,
    "failure_shape": "",
    "needs_glob": "",
    "glob_failed": "",
    "needs_files": [],
    "read_failed": "",
    "tests_primary": False,
    "has_build_signal": False,
    "kind_hint": "python_module",
}


def _decide(**overrides: Any) -> tuple[str, str, bool, bool]:
    bundle = _SignalBundle(**{**_DEFAULTS, **overrides})
    decision = _advance(bundle)
    return decision.target, decision.kind, decision.build, decision.needs_decider


# --- one case per table row (happy path) ---


def test_row1_fix_cont_needs_another_run() -> None:
    assert _decide(fix_chain=True, needs_another_run=True) == (
        "need-run",
        "need_run",
        False,
        False,
    )


def test_row2_fix_cont_localized_re_fixes() -> None:
    assert _decide(fix_chain=True, has_refixed=False, failure_shape="localized") == (
        "re-fix",
        "re_fix",
        True,
        False,
    )


def test_fix_cont_unevidenced_with_test_files_to_read_reads_them() -> None:
    # #182: the read round sits between the run leg and the re-fix
    decision = _decide(
        fix_chain=True, failure_shape="unevidenced", needs_files=["test_x.py"]
    )
    assert decision == ("need-files", "need_files", False, False)


def test_fix_cont_unevidenced_with_nothing_to_read_is_terminal() -> None:
    assert _decide(fix_chain=True, failure_shape="unevidenced")[0] == "run-verdict"


def test_fix_cont_never_reads_once_the_re_fix_has_run() -> None:
    decision = _decide(
        fix_chain=True,
        has_refixed=True,
        failure_shape="unevidenced",
        needs_files=["test_x.py"],
    )
    assert decision[0] == "run-verdict"


def test_row3_fix_cont_falls_through_to_run_verdict() -> None:
    assert _decide(fix_chain=True, failure_shape="structural") == (
        "run-verdict",
        "run_verdict",
        False,
        False,
    )


def test_row4_run_with_run_block_is_run_verdict() -> None:
    assert _decide(run_signal=True, has_run_block=True) == (
        "run-verdict",
        "run_verdict",
        False,
        False,
    )


def test_row5_run_without_run_block_needs_run() -> None:
    assert _decide(run_signal=True, has_run_block=False) == (
        "need-run",
        "need_run",
        False,
        False,
    )


def test_row6_explain_ungrounded_is_not_grounded() -> None:
    assert _decide(is_explain=True, explain_ungrounded=True) == (
        "not-grounded",
        "not_grounded",
        False,
        False,
    )


def test_row7_explain_grounded_routes_to_the_explainer_seat() -> None:
    assert _decide(is_explain=True, explain_ungrounded=False) == (
        "explainer",
        "explanation",
        False,
        False,
    )


def test_defer_recall_falls_through_to_the_decider() -> None:
    # #82 deep recall: a loose maybe_recall turn (is_explain, but the tight
    # _RECALL_RE did NOT resolve it structurally) defers to the guarded
    # model-decider rather than assuming the guessing explainer seat. It
    # outranks _explain_explainer so an ambiguous ordinal question is never
    # answered by speculation.
    assert _decide(is_explain=True, defer_recall=True) == ("", "", False, True)


def test_defer_recap_falls_through_to_the_decider() -> None:
    # Review round 2 new blocker 1/3: mirrors defer_recall exactly — a loose
    # maybe_recap turn defers to the guarded model-decider rather than the
    # guessing explainer seat.
    assert _decide(is_explain=True, defer_recap=True) == ("", "", False, True)


# --- glob->read grounded-explain (WS-3 slice 1, docs/plans/2026-07-14-glob-
# read-grounded-explain-design.md): two new CHAIN_EXPLAIN rows, placed after
# recall-answer/not-grounded/defer and before the explainer row ---


def test_explain_needs_glob_routes_to_need_glob() -> None:
    assert _decide(is_explain=True, needs_glob="classify,decide,routing") == (
        "need-glob",
        "need_glob",
        False,
        False,
    )


def test_explain_glob_failed_alone_also_routes_to_need_glob() -> None:
    assert _decide(
        is_explain=True,
        glob_failed="no file matching 'classify' in the workspace listing",
    ) == ("need-glob", "need_glob", False, False)


def test_explain_needs_files_routes_to_need_files() -> None:
    assert _decide(is_explain=True, needs_files=["classify.py"]) == (
        "need-files",
        "need_files",
        False,
        False,
    )


def test_explain_read_failed_alone_also_routes_to_need_files() -> None:
    assert _decide(
        is_explain=True,
        read_failed="could not read classify.py: client read failed",
    ) == ("need-files", "need_files", False, False)


def test_explain_needs_glob_never_fires_for_a_build_turn() -> None:
    # isolation: is_explain=False (a build turn) with needs_glob set must take
    # CHAIN_BUILD's own row, never the new explain-discovery row — the target
    # tuple is identical either way, so this is pinned via chain/step_index.
    decision = _advance(_SignalBundle(**{**_DEFAULTS, "needs_glob": "storage"}))
    assert decision.chain == "build"
    assert decision.step_index == 0


def test_explain_needs_files_never_fires_for_a_build_turn() -> None:
    decision = _advance(_SignalBundle(**{**_DEFAULTS, "needs_files": ["storage.py"]}))
    assert decision.chain == "build"
    assert decision.step_index == 1


def test_explain_needs_glob_outranks_the_explainer_row() -> None:
    decision = _decide(is_explain=True, needs_glob="classify")
    assert decision == ("need-glob", "need_glob", False, False)


def test_explain_needs_files_outranks_the_explainer_row() -> None:
    decision = _decide(is_explain=True, needs_files=["classify.py"])
    assert decision == ("need-files", "need_files", False, False)


def test_explain_needs_self_files_routes_to_the_self_read_step() -> None:
    # #144 serve-native self-reference: the serve reads its own script
    # without the client seam — a distinct step so the caller can execute
    # the read natively instead of emitting a ClientToolCall.
    decision = _decide(
        is_explain=True,
        needs_self_files=[".llm-orc/scripts/agentic_serving/resolve.py"],
    )
    assert decision == ("need-self-files", "need_self_files", False, False)


def test_self_files_never_fires_off_the_explain_chain() -> None:
    # Isolation: needs_self_files without is_explain must not route — the
    # self-read seam is explain-discovery's, and a stray signal on any
    # other turn falls through to the decider like today.
    decision = _advance(_SignalBundle(**{**_DEFAULTS, "needs_self_files": ["x.py"]}))
    assert decision.needs_decider is True


def test_chain_explain_row_order_is_recall_notgrounded_defer_glob_files_explainer() -> (
    None
):
    from chain_plan import CHAIN_EXPLAIN  # noqa: PLC0415

    targets = [step.target for step in CHAIN_EXPLAIN.steps]
    assert targets == [
        "recall-answer",
        "not-grounded",
        "",  # defer to the guarded decider (recall)
        "",  # defer to the guarded decider (recap, review round 2)
        "need-glob",
        "need-files",
        "need-self-files",  # #144: before the explainer, after the client seams
        "need-grep",  # #121: the content-grep round for the fall-through
        "explainer",  # #121 defer-pick row: fail-open target, resolve upgrades
        "explainer",
    ]


def test_row8_build_needs_glob() -> None:
    assert _decide(needs_glob="storage") == (
        "need-glob",
        "need_glob",
        False,
        False,
    )


def test_row8_build_glob_failed_alone_also_needs_glob_target() -> None:
    assert _decide(glob_failed="no file matching 'storage'") == (
        "need-glob",
        "need_glob",
        False,
        False,
    )


def test_row9_build_needs_files() -> None:
    assert _decide(needs_files=["a.py"]) == (
        "need-files",
        "need_files",
        False,
        False,
    )


def test_row9_build_read_failed_alone_also_needs_files_target() -> None:
    assert _decide(read_failed="could not read a.py: client read failed") == (
        "need-files",
        "need_files",
        False,
        False,
    )


def test_row10_build_tests_primary_routes_to_the_tests_seat() -> None:
    assert _decide(tests_primary=True) == (
        "tests-seat",
        "python_tests",
        True,
        False,
    )


def test_row11_build_code_seat_kind_is_the_dynamic_kind_hint() -> None:
    assert _decide(has_build_signal=True, kind_hint="python_module") == (
        "code-seat",
        "python_module",
        True,
        False,
    )


def test_row11_build_code_seat_kind_hint_passes_through_unchanged() -> None:
    # proves row 11's kind is genuinely dynamic, not a memorized literal
    assert _decide(has_build_signal=True, kind_hint="python_script") == (
        "code-seat",
        "python_script",
        True,
        False,
    )


def test_row12_empty_bundle_falls_through_to_the_decider() -> None:
    assert _decide() == ("", "", False, True)


# --- ordering-sensitive edges (brief: fix_chain x {needs_another_run,
# localized+not-refixed, has_refixed, structural}) ---


def test_fix_chain_has_refixed_blocks_re_fix_even_when_localized() -> None:
    # the one-round bound: a second write's run has already come back —
    # even a localized red verdict must not re-fix a second time
    assert _decide(fix_chain=True, has_refixed=True, failure_shape="localized") == (
        "run-verdict",
        "run_verdict",
        False,
        False,
    )


def test_fix_chain_structural_stays_on_the_honest_red_terminal() -> None:
    assert _decide(fix_chain=True, has_refixed=False, failure_shape="structural") == (
        "run-verdict",
        "run_verdict",
        False,
        False,
    )


# --- ordering-sensitive edges: needs_glob + needs_files both set (glob
# must win) ---


def test_glob_and_files_both_set_glob_wins() -> None:
    assert _decide(needs_glob="storage", needs_files=["a.py"]) == (
        "need-glob",
        "need_glob",
        False,
        False,
    )


# --- ordering-sensitive edges: tests_primary + has_build_signal both set
# (tests wins) ---


def test_tests_primary_and_build_signal_both_set_tests_wins() -> None:
    assert _decide(tests_primary=True, has_build_signal=True) == (
        "tests-seat",
        "python_tests",
        True,
        False,
    )


# --- cross-chain priority proofs: the table order is the whole contract ---


def test_fix_chain_outranks_every_other_signal() -> None:
    decision = _decide(
        fix_chain=True,
        needs_another_run=True,
        run_signal=True,
        has_run_block=True,
        is_explain=True,
        explain_ungrounded=True,
        needs_glob="storage",
        needs_files=["a.py"],
        tests_primary=True,
        has_build_signal=True,
    )
    assert decision == ("need-run", "need_run", False, False)


def test_run_signal_outranks_explain_and_build_when_not_fix_chain() -> None:
    decision = _decide(
        run_signal=True,
        has_run_block=True,
        is_explain=True,
        explain_ungrounded=True,
        needs_glob="storage",
        tests_primary=True,
        has_build_signal=True,
    )
    assert decision == ("run-verdict", "run_verdict", False, False)


def test_explain_outranks_build_when_not_fix_chain_or_run() -> None:
    # needs_glob/needs_files are no longer build-exclusive signals (glob->read
    # grounded-explain added is_explain-gated rows that consume them too), so
    # this probe uses only the build-only signals (tests_primary,
    # has_build_signal) to isolate "explain chain outranks build chain".
    decision = _decide(
        is_explain=True,
        explain_ungrounded=False,
        tests_primary=True,
        has_build_signal=True,
    )
    assert decision == ("explainer", "explanation", False, False)


# --- the table walk itself: first-match order and step bookkeeping ---


def test_advance_tags_the_firing_step_with_its_chain_and_index() -> None:
    decision = _advance(_SignalBundle(**{**_DEFAULTS, "tests_primary": True}))
    assert decision.chain == "build"
    assert decision.step_index == 2  # need-glob(0), need-files(1), tests-seat(2)


def test_advance_reports_the_decider_step_index() -> None:
    decision = _advance(_SignalBundle(**_DEFAULTS))
    assert decision.chain == "decider"
    assert decision.step_index == 0


def test_explain_needs_grep_routes_to_the_grep_round() -> None:
    # #121 content-grep: one def-anchored grep round for the explain
    # fall-through residue.
    assert _decide(is_explain=True, needs_grep="recall,ledger,built") == (
        "need-grep",
        "need_grep",
        False,
        False,
    )


def test_defer_pick_keeps_the_fail_open_explainer_target() -> None:
    # #121 final-review change 5: defer_pick must NOT ride the empty-target
    # needs_decider convention — its row carries the explainer target and
    # resolve upgrades it on a valid pick.
    assert _decide(is_explain=True, defer_pick=True) == (
        "explainer",
        "explanation",
        False,
        False,
    )


def test_grep_signals_never_fire_off_the_explain_chain() -> None:
    decision = _advance(
        _SignalBundle(**{**_DEFAULTS, "needs_grep": "recall", "defer_pick": True})
    )
    assert decision.needs_decider is True
