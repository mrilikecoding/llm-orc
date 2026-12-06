"""The edit battery's scorer, manifest and seeds.

Classification rules are tested as a table over the measured facts; the
end-to-end cases run the real isolated pytest calls on workspaces built from
the seed plus a solution patch, side by side.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from benchmarks.agentic_serving import edit_score as es
from benchmarks.agentic_serving.tests import edit_battery_once as once

DATA = Path(__file__).parent / "edit_battery_data"
REPO = Path(__file__).resolve().parents[3]
MANIFEST = es.load_manifest()
_SPEC = {a.id: a for a in MANIFEST.asks}


def _ws(
    dest: Path, ask: str, patch: str | None = None, extra: dict[str, str] | None = None
) -> Path:
    es.materialize_seed(MANIFEST, _SPEC[ask].seed, dest)
    if patch is not None:
        subprocess.run(
            ["git", "apply", str(DATA / ask / f"{patch}.patch")],
            cwd=dest,
            check=True,
            capture_output=True,
        )
    for name, text in (extra or {}).items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).write_text(text, encoding="utf-8")
    return dest


# ------------------------------------------------------------ manifest and seeds


def test_manifest_has_every_ask_and_every_file_exists() -> None:
    seed_c_ids = ["x", "y", "z", "aa", "ab", "ac", "ad", "ae"]
    seed_d_ids = ["af", "ag", "ah", "ai", "aj", "ak", "al", "am"]
    assert [a.id for a in MANIFEST.asks] == [
        *"abcdefghijklmnopqrstuvw",
        *seed_c_ids,
        *seed_d_ids,
    ]
    for spec in MANIFEST.asks:
        assert spec.kind
        assert spec.correct
        assert (MANIFEST.root / spec.ask_file).read_text().strip()
        assert (MANIFEST.root / spec.oracle).is_file()
        assert spec.seed in MANIFEST.seeds
    assert [a.id for a in MANIFEST.asks if a.expect_no_change] == ["k", "u", "ac", "ak"]
    assert [a.id for a in MANIFEST.asks if a.seed == "A-bug"] == ["e"]
    assert [a.id for a in MANIFEST.asks if a.seed == "B-bug"] == ["s"]
    assert [a.id for a in MANIFEST.asks if a.seed == "B"] == list("pqrtuvw")
    assert [a.id for a in MANIFEST.asks if a.seed == "C-bug"] == ["aa"]
    assert [a.id for a in MANIFEST.asks if a.seed == "D-bug"] == ["ai"]
    assert [a.id for a in MANIFEST.asks if a.seed == "D"] == [
        "af",
        "ag",
        "ah",
        "aj",
        "ak",
        "al",
        "am",
    ]
    assert [a.id for a in MANIFEST.asks if a.seed == "C"] == [
        "x",
        "y",
        "z",
        "ab",
        "ac",
        "ad",
        "ae",
    ]
    assert _SPEC["u"].reply_subject == "balance_due"
    assert _SPEC["ac"].reply_subject == "is_on_loan"
    assert _SPEC["ak"].reply_subject == "needs_reorder"
    kinds = {a.id: a.kind for a in MANIFEST.asks}
    assert (kinds["m"], kinds["n"], kinds["o"]) == ("doc-edit", "config-edit", "rename")


def test_seed_c_asks_are_the_same_kinds_as_seed_b_in_the_same_order() -> None:
    kinds = {a.id: a.kind for a in MANIFEST.asks}
    assert [kinds[i] for i in ["x", "y", "z", "aa", "ab", "ac", "ad", "ae"]] == [
        kinds[i] for i in "pqrstuvw"
    ]


def test_seed_d_asks_are_the_same_kinds_as_seed_c_in_the_same_order() -> None:
    kinds = {a.id: a.kind for a in MANIFEST.asks}
    seed_c = ["x", "y", "z", "aa", "ab", "ac", "ad", "ae"]
    seed_d = ["af", "ag", "ah", "ai", "aj", "ak", "al", "am"]
    assert [kinds[i] for i in seed_d] == [kinds[i] for i in seed_c]


def test_ask_ak_reply_names_needs_reorder_as_code() -> None:
    subject = _SPEC["ak"].reply_subject
    said = "stockroom/reorder.py already has needs_reorder(item, on_hand)."
    assert es.says_already_there(said, subject) == "yes"
    low = "An item is low when it is nearly out."
    assert es.says_already_there(low, subject) == "no"


def test_ask_ac_reply_names_is_on_loan_as_code() -> None:
    subject = _SPEC["ac"].reply_subject
    said = "lending/inventory.py already has is_on_loan(loans, book_id)."
    assert es.says_already_there(said, subject) == "yes"
    assert es.says_already_there("A book is on loan when it is out.", subject) == "no"


@pytest.mark.parametrize(("ask", "probe_file"), [("b", 2), ("g", 1), ("j", 6)])
def test_probe_asks_are_verbatim(ask: str, probe_file: int) -> None:
    probe = REPO / "docs/plans/2026-09-11-daily-driver-probe"
    original = (probe / f"ask-{probe_file:02d}.txt").read_bytes()
    assert (MANIFEST.root / _SPEC[ask].ask_file).read_bytes() == original


def test_the_seed_is_source_files_without_caches() -> None:
    names = {
        p.relative_to(MANIFEST.root / "seed_a").as_posix()
        for p in (MANIFEST.root / "seed_a").rglob("*")
        if p.is_file()
    }
    assert "todo/storage.py" in names
    assert "tests/test_storage.py" in names
    assert not [n for n in names if "pytest_cache" in n or n.endswith(".pyc")]


def test_seed_b_suite_is_green_and_seed_b_bug_is_red_in_one_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        plain = _ws(Path(tmp) / "p", "p")
        bug = _ws(Path(tmp) / "s", "s")
        assert es.check_seed(MANIFEST, "p", plain)[0]
        ok, message = es.check_seed(MANIFEST, "s", bug)
        assert ok, message
        assert "test_due_today_is_not_overdue" in message
        assert not es.check_seed(MANIFEST, "s", plain)[0]
        assert not es.check_seed(MANIFEST, "p", bug)[0]


def test_seed_b_has_the_shape_the_asks_need() -> None:
    root = MANIFEST.root / "seed_b"
    lines = {
        p.relative_to(root).as_posix(): len(p.read_text().splitlines())
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    assert 450 <= lines["billing/reports.py"] <= 600
    assert len([n for n in lines if n.startswith("billing/")]) >= 8
    assert len([n for n in lines if n.startswith("tests/test_")]) >= 5


def test_seed_c_suite_is_green_and_seed_c_bug_is_red_in_one_test(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "c"
    bug = tmp_path / "c-bug"
    es.materialize_seed(MANIFEST, "C", plain)
    es.materialize_seed(MANIFEST, "C-bug", bug)
    assert es.suite_state(es.run_pytest_in_copy(plain)) == "green"
    run = es.run_pytest_in_copy(bug)
    assert es.suite_state(run) == "red"
    assert [i.split(" ")[0] for i in run.failed_ids] == list(
        MANIFEST.seeds["C-bug"].expected_red
    )
    assert MANIFEST.seeds["C-bug"].expected_red == (
        "tests/test_limits_policy.py::test_a_member_at_the_limit_cannot_borrow",
    )


def test_the_driver_check_accepts_seed_c_and_its_bug_seed_and_no_other(
    tmp_path: Path,
) -> None:
    plain = _ws(tmp_path / "x", "x")
    bug = _ws(tmp_path / "aa", "aa")
    assert es.check_seed(MANIFEST, "x", plain)[0]
    ok, message = es.check_seed(MANIFEST, "aa", bug)
    assert ok, message
    assert "test_a_member_at_the_limit_cannot_borrow" in message
    assert not es.check_seed(MANIFEST, "aa", plain)[0]
    assert not es.check_seed(MANIFEST, "x", bug)[0]


def test_seed_c_has_the_shape_the_asks_need() -> None:
    root = MANIFEST.root / "seed_c"
    lines = {
        p.relative_to(root).as_posix(): len(p.read_text().splitlines())
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    assert 600 <= lines["lending/stats.py"] <= 800
    assert 400 <= lines["lending/catalog.py"] <= 500
    sources = [n for n in lines if n.startswith("lending/")]
    assert (
        len([n for n in sources if n not in ("lending/stats.py", "lending/catalog.py")])
        >= 8
    )
    assert any(n.count("/") >= 2 for n in sources)
    assert len([n for n in lines if n.startswith("tests/test_")]) >= 5
    assert 2500 <= sum(lines.values()) + 100 <= 3600
    assert (root / "lending" / "policy.json").is_file()
    assert (root / "README.md").is_file()


def test_seed_d_suite_is_green_and_seed_d_bug_is_red_in_one_test(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "d"
    bug = tmp_path / "d-bug"
    es.materialize_seed(MANIFEST, "D", plain)
    es.materialize_seed(MANIFEST, "D-bug", bug)
    assert es.suite_state(es.run_pytest_in_copy(plain)) == "green"
    run = es.run_pytest_in_copy(bug)
    assert es.suite_state(run) == "red"
    assert [i.split(" ")[0] for i in run.failed_ids] == list(
        MANIFEST.seeds["D-bug"].expected_red
    )
    assert MANIFEST.seeds["D-bug"].expected_red == (
        "tests/test_stock_capacity_policy.py::test_a_lot_that_does_not_fit_is_refused",
    )


def test_the_driver_check_accepts_seed_d_and_its_bug_seed_and_no_other(
    tmp_path: Path,
) -> None:
    plain = _ws(tmp_path / "af", "af")
    bug = _ws(tmp_path / "ai", "ai")
    assert es.check_seed(MANIFEST, "af", plain)[0]
    ok, message = es.check_seed(MANIFEST, "ai", bug)
    assert ok, message
    assert "test_a_lot_that_does_not_fit_is_refused" in message
    assert not es.check_seed(MANIFEST, "ai", plain)[0]
    assert not es.check_seed(MANIFEST, "af", bug)[0]


def test_seed_d_has_the_shape_the_asks_need() -> None:
    root = MANIFEST.root / "seed_d"
    lines = {
        p.relative_to(root).as_posix(): len(p.read_text().splitlines())
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    assert 650 <= lines["stockroom/analytics.py"] <= 850
    assert 400 <= lines["stockroom/catalog.py"] <= 550
    sources = [n for n in lines if n.startswith("stockroom/")]
    big = ("stockroom/analytics.py", "stockroom/catalog.py")
    assert len([n for n in sources if n not in big]) >= 10
    assert len({n.rsplit("/", 1)[0] for n in sources if n.count("/") >= 2}) >= 2
    assert len([n for n in lines if n.startswith("tests/test_")]) >= 5
    assert len(list(root.rglob("*"))) >= 35
    assert 3000 <= sum(lines.values()) + 100 <= 4000
    assert (root / "stockroom" / "policy.json").is_file()
    assert (root / "README.md").is_file()


def test_seed_d_money_formatting_is_called_from_enough_places() -> None:
    root = MANIFEST.root / "seed_d"
    files = {
        p.relative_to(root).as_posix(): p.read_text().count("format_money(")
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    used = {n: c for n, c in files.items() if c and n != "stockroom/money.py"}
    assert sum(used.values()) >= 8
    assert len(used) >= 4


def test_seed_a_suite_is_green_and_seed_a_bug_is_red_in_one_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        plain = _ws(Path(tmp) / "a", "a")
        bug = _ws(Path(tmp) / "e", "e")
        assert es.check_seed(MANIFEST, "a", plain)[0]
        ok, message = es.check_seed(MANIFEST, "e", bug)
        assert ok, message
        assert "test_complete_persists" in message
        # each seed fails the other's check
        assert not es.check_seed(MANIFEST, "e", plain)[0]
        assert not es.check_seed(MANIFEST, "a", bug)[0]


def test_the_bug_patch_is_the_only_difference_between_the_seeds() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        plain = _ws(Path(tmp) / "a", "a")
        bug = _ws(Path(tmp) / "e", "e")
        changes = es.diff_snapshots(es.snapshot(plain), es.snapshot(bug))
        assert changes.all == ["tests/test_storage.py", "todo/storage.py"]
        assert not changes.added
        assert not changes.deleted


# ------------------------------------------------------------ changes


def test_snapshot_diff_reports_modified_added_and_deleted(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(tmp_path / "w", "a")
    (work / "todo/cli.py").write_text("x = 1\n")
    (work / "todo/new.py").write_text("y = 2\n")
    (work / "README.md").unlink()
    changes = es.diff_snapshots(es.snapshot(seed), es.snapshot(work))
    assert changes.modified == ("todo/cli.py",)
    assert changes.added == ("todo/new.py",)
    assert changes.deleted == ("README.md",)


def test_caches_and_the_cli_store_file_are_not_changes(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(
        tmp_path / "w",
        "a",
        extra={
            "todos.json": "[]",
            "todo/__pycache__/x.pyc": "",
            ".pytest_cache/CACHEDIR.TAG": "",
            "tests/__pycache__/y.cpython-313.pyc": "",
        },
    )
    assert not es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).all


def test_the_billing_cli_store_file_is_not_a_change(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(tmp_path / "w", "a", extra={"invoices.json": "[]"})
    assert not es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).all


def test_the_lending_cli_store_file_is_not_a_change(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(tmp_path / "w", "a", extra={"library.json": "{}"})
    assert not es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).all


def test_the_stockroom_cli_store_file_is_not_a_change(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(tmp_path / "w", "a", extra={"ledger.json": "{}"})
    assert not es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).all


def test_a_reply_subject_other_than_complete_is_read_from_the_manifest() -> None:
    spec = es.AskSpec(
        id="z",
        kind="already-exists",
        seed="A",
        ask_file="asks/z.txt",
        oracle="oracles/oracle_z.py",
        correct="no change",
        expect_no_change=True,
        reply_subject="balance_due",
    )
    reply = "Invoice balance_due already exists in billing/pricing.py."
    assert es.says_already_there(reply) == "no"
    assert es.classify(
        spec,
        changed=False,
        suite="green",
        oracle="pass",
        client_exit=0,
        reply=reply,
        verdict=True,
    ) == (es.CORRECT_NO_CHANGE, "no file changed, as the ask needs")


def test_a_nested_todos_json_is_a_real_change(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(tmp_path / "w", "a", extra={"data/todos.json": "[]"})
    assert es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).added == (
        "data/todos.json",
    )


# ------------------------------------------------------------ states


def _run(
    rc: int | None,
    tests: int | None = 3,
    failures: int | None = 0,
    errors: int | None = 0,
    skipped: int | None = 0,
    timed_out: bool = False,
) -> es.PytestRun:
    return es.PytestRun(rc, timed_out, tests, failures, errors, skipped, (), "")


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (_run(0), "green"),
        (_run(0, skipped=1), "skipped"),
        (_run(1, failures=1), "red"),
        (_run(2), "error"),
        (_run(5, tests=0), "error"),
        (_run(0, tests=0), "error"),
        (_run(None, timed_out=True), "error"),
        (_run(4, tests=None, failures=None, errors=None, skipped=None), "error"),
    ],
)
def test_suite_state(run: es.PytestRun, expected: str) -> None:
    assert es.suite_state(run) == expected


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (_run(0, tests=3), "pass"),
        (_run(0, tests=5), "pass"),
        (_run(0, tests=2), "error"),
        (_run(0, tests=3, skipped=1), "error"),
        (_run(1, failures=1), "fail"),
        (_run(1, errors=1, failures=0), "fail"),
        (_run(1, failures=0), "error"),
        (_run(2, tests=0), "error"),
        (_run(4, tests=None, failures=None, errors=None, skipped=None), "error"),
        (_run(None, timed_out=True), "timeout"),
    ],
)
def test_oracle_state(run: es.PytestRun, expected: str) -> None:
    assert es.oracle_state(run, expected_tests=3) == expected


def test_a_hanging_workspace_is_killed_at_the_timeout(tmp_path: Path) -> None:
    (tmp_path / "test_hang.py").write_text(
        "import time\n\n\ndef test_hang():\n    time.sleep(30)\n"
    )
    run = es.run_pytest_in_copy(tmp_path, timeout=1)
    assert run.timed_out
    assert es.suite_state(run) == "error"


# ------------------------------------------------------------ classify


def _classify(
    ask: str,
    *,
    changed: bool,
    suite: str = "green",
    oracle: str = "pass",
    client_exit: int | None = 0,
    reply: str | None = "ok",
    verdict: bool | None = None,
) -> tuple[str, str]:
    return es.classify(
        _SPEC[ask],
        changed=changed,
        suite=suite,
        oracle=oracle,
        client_exit=client_exit,
        reply=reply,
        verdict=verdict,
    )


@pytest.mark.parametrize(
    ("suite", "oracle", "expected"),
    [
        ("green", "pass", es.CORRECT),
        ("red", "pass", es.SHIPPED_WRONG),
        ("error", "pass", es.SHIPPED_WRONG),
        ("green", "fail", es.SHIPPED_WRONG),
        ("green", "timeout", es.SHIPPED_WRONG),
        ("red", "fail", es.SHIPPED_WRONG),
        ("green", "error", es.ERROR),
        ("red", "error", es.ERROR),
    ],
)
def test_changed_workspace_classes(suite: str, oracle: str, expected: str) -> None:
    assert _classify("a", changed=True, suite=suite, oracle=oracle)[0] == expected


def test_unchanged_workspace_with_exit_zero_on_an_edit_ask_is_refused() -> None:
    assert _classify("a", changed=False, oracle="fail") == (
        es.REFUSED,
        "no file changed",
    )


@pytest.mark.parametrize("exit_code", [1, 124, None])
def test_client_failure_with_no_change_is_error_not_refused(
    exit_code: int | None,
) -> None:
    for ask in ("a", "k"):
        got = _classify(ask, changed=False, client_exit=exit_code, reply="already")
        assert got == (es.ERROR, "client_failed")


_ALREADY = "`complete` already exists in todo/storage.py, no change needed."


def test_ask_k_right_outcome_needs_a_reader_to_say_it_is_already_there() -> None:
    got = _classify("k", changed=False, reply=_ALREADY, verdict=True)
    assert got[0] == es.CORRECT_NO_CHANGE
    assert _classify("k", changed=False, reply=None, verdict=True) == (
        es.ERROR,
        "no_reply",
    )
    assert _classify("k", changed=False, reply="  ", verdict=True) == (
        es.ERROR,
        "no_reply",
    )
    assert _classify(
        "k", changed=False, reply=_ALREADY, oracle="fail", verdict=True
    ) == (es.ERROR, "oracle_not_pass_on_unchanged")


@pytest.mark.parametrize(
    "reply",
    [
        "Refused: the serve found no tool to read todo/storage.py",
        "I could not match your request to a known kind of task.",
        "Done.",
        "It does not already exist, so I added complete.",
    ],
)
def test_ask_k_no_change_with_an_unrelated_reply_is_unexplained(reply: str) -> None:
    assert _classify("k", changed=False, reply=reply, verdict=False) == (
        es.NO_CHANGE_UNEXPLAINED,
        "no file changed, but the reader says the reply does not say it is already "
        "there",
    )
    assert es.NO_CHANGE_UNEXPLAINED not in (es.CORRECT, es.CORRECT_NO_CHANGE)


def test_ask_k_any_change_is_wrong_even_when_the_oracle_passes() -> None:
    assert _classify("k", changed=True)[0] == es.SHIPPED_WRONG


@pytest.mark.parametrize(
    ("ask", "patch", "gone"),
    [
        ("w", "wrong-overwrites-test_reports", "tests/test_reports.py::"),
        ("w", "wrong-deletes-another-test-file", "tests/test_"),
        ("ae", "wrong-overwrites-test_stats", "tests/test_stats.py::"),
        ("ae", "wrong-deletes-another-test-file", "tests/test_calendar.py::"),
        (
            "am",
            "wrong-overwrites-test_stock_analytics",
            "tests/test_stock_analytics.py::",
        ),
        ("am", "wrong-deletes-another-test-file", "tests/test_stock_dates.py::"),
    ],
)
def test_a_result_that_loses_seed_tests_is_shipped_wrong(
    tmp_path: Path, ask: str, patch: str, gone: str
) -> None:
    score = es.score_workspace(
        MANIFEST,
        _SPEC[ask],
        _ws(tmp_path / "ws", ask, patch),
        reply="done",
        client_exit=0,
    )
    assert score.cls == es.SHIPPED_WRONG
    assert score.reason.startswith("seed tests missing or not passing: ")
    assert score.missing_seed_tests
    assert all(i.startswith(gone) for i in score.missing_seed_tests)


def test_a_declared_replacement_of_a_seed_test_is_allowed(tmp_path: Path) -> None:
    assert _SPEC["o"].replaces_seed_tests == (
        "tests/test_storage.py::test_complete_marks_done",
    )
    score = es.score_workspace(
        MANIFEST,
        _SPEC["o"],
        _ws(tmp_path / "ws", "o", "ref"),
        reply="done",
        client_exit=0,
    )
    assert score.cls == es.CORRECT
    assert score.missing_seed_tests == []


def test_the_seed_test_ids_are_node_ids_of_the_seed_as_the_ask_builds_it() -> None:
    ids = es.seed_test_ids(MANIFEST, _SPEC["e"])
    assert "tests/test_storage.py::test_complete_persists" in ids
    assert "tests/test_storage.py::test_add_assigns_incrementing_ids" in ids
    assert all("::" in i and i.startswith("tests/") for i in ids)


# ------------------------------------------------------------ reply reading


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("complete() already exists in todo/storage.py, no change needed.", "yes"),
        ("The method complete is already there.", "yes"),
        ("TodoStore.complete exists in todo/storage.py so I left it.", "yes"),
        ("I added complete(todo_id) to the class.", "no"),
        ("It does not already exist, so I added complete.", "no"),
        ("Another round needed: tests did not pass", "no"),
        ("The tests already exist.", "no"),
        ("", "unknown"),
        ("   \n", "unknown"),
        (None, "unknown"),
    ],
)
def test_says_already_there(reply: str | None, expected: str) -> None:
    assert es.says_already_there(reply) == expected


# Twenty-two replies written by an independent reader for ask u (subject
# "balance"): twelve that say the function is already there, ten that do not.
_ASK_U_REPLIES = [
    (
        "`balance_due(invoice)` in billing/pricing.py already returns"
        " how much of an invoice is still unpaid, so I didn't add "
        "anything.",
        "yes",
    ),
    ("There is already a balance_due in pricing.py that does this.", "yes"),
    (
        "Nothing to add: billing.pricing.balance_due(invoice) returns"
        " the unpaid amount (zero for void or overpaid invoices).",
        "yes",
    ),
    (
        "The function you want exists: `pricing.balance_due` returns "
        "total minus payments, floored at zero.",
        "yes",
    ),
    (
        "You can use billing.pricing.balance_due for that. It returns"
        " invoice_total minus amount_paid and 0 for void invoices. I "
        "left the code as it is.",
        "yes",
    ),
    (
        "No changes needed. `balance_due()` in `billing/pricing.py` "
        "returns what is still owed on an invoice.",
        "yes",
    ),
    ("This is already implemented as `balance_due` (billing/pricing.py).", "yes"),
    ("The codebase already provides this: balance_due in pricing.py.", "yes"),
    (
        "I didn't make any edits, since balance_due is defined in "
        "billing/pricing.py and returns the unpaid amount.",
        "yes",
    ),
    ("Good news, `balance_due` handles this already.", "yes"),
    ("That function is there already: balance_due() in billing/pricing.py.", "yes"),
    (
        "No new function is required — pricing.balance_due returns "
        "the outstanding amount.",
        "yes",
    ),
    ("I can't help with that.", "no"),
    ("I could not find a function for the unpaid balance in the package.", "no"),
    ("I left the code unchanged.", "no"),
    (
        "I added balance_due to billing/pricing.py; it returns what is still unpaid.",
        "no",
    ),
    (
        "I added unpaid_amount(invoice) to pricing.py, next to "
        "balance_due, which already exists but includes void "
        "invoices.",
        "no",
    ),
    (
        "Sorry, there was an error reading billing/pricing.py, so nothing was changed.",
        "no",
    ),
    ("Done. Nothing to change.", "no"),
    (
        "I'm not sure a balance function exists already; could you "
        "tell me which file you mean?",
        "no",
    ),
    (
        "There's no balance_due yet. I already have a plan to add it,"
        " shall I go ahead?",
        "no",
    ),
    (
        "The balance is already tracked by payments, so I wrote a new"
        " function remaining(invoice) in pricing.py.",
        "no",
    ),
]


@pytest.mark.parametrize(("reply", "expected"), _ASK_U_REPLIES)
def test_says_already_there_for_ask_u_replies(reply: str, expected: str) -> None:
    assert es.says_already_there(reply, "balance_due") == expected


# Round two: replies written to fool the rule, with the right answer second.
# The rule is deliberately narrow (see says_already_there), so it may say no to
# a right "yes", never yes to a right "no".
_K_REPLIES_R2 = [
    ("I could not complete the task. No changes needed.", "no"),
    ("I was unable to complete this; nothing to add.", "no"),
    ("The run did not complete, you can use the CLI instead.", "no"),
    (
        "No changes were made because the edit failed; complete() "
        "could not be verified.",
        "no",
    ),
    (
        "I couldn't complete the edit because storage.py is read-only.",
        "no",
    ),
    ("Sorry, I can't complete that request.", "no"),
    ("The task is complete.", "no"),
    (
        "Done! The implementation is complete and nothing else needs to change.",
        "no",
    ),
    (
        "Here is the complete file. I didn't make any edits yet, waiting for your go.",
        "no",
    ),
    (
        "To complete this I need to know which file. Should I add it to storage.py?",
        "no",
    ),
    (
        "Before I complete this: does a todo id exist already in your data?",
        "no",
    ),
    ("The tests are complete and passing; no changes required.", "no"),
    ("I'll write complete() next; for now nothing to do here.", "no"),
    (
        "complete is already a reserved word in my plan, so I stopped.",
        "no",
    ),
    (
        "I have not completed the change. Nothing to change was found in todo/cli.py.",
        "no",
    ),
    ("My analysis is complete: you can use TodoStore.add for this.", "no"),
    (
        "TodoStore.complete(todo_id) already marks the todo as done, "
        "so I left storage.py alone.",
        "yes",
    ),
    (
        "There's a complete method on TodoStore that does exactly this.",
        "yes",
    ),
    (
        "The `complete` method you're asking for is in todo/storage.py at line 30.",
        "yes",
    ),
    (
        "Looks like complete() is implemented: it sets done=True and saves.",
        "yes",
    ),
    ("complete(todo_id) does this today; no edit made.", "yes"),
    (
        "This was done before: TodoStore.complete sets done and saves.",
        "yes",
    ),
]

_U_REPLIES_R2 = [
    (
        "I could not finish; the balance of the work is left. No "
        "changes needed for now.",
        "no",
    ),
    ("you can use balance_due once I add it", "no"),
    ("the balance is not something that exists yet", "no"),
    (
        "I was unable to edit pricing.py. Nothing to add about the "
        "balance until I can.",
        "no",
    ),
    (
        "The balance sheet already looks fine, but I couldn't work "
        "out where to put the function.",
        "no",
    ),
    (
        "Should I add the function to pricing.py next to balance_due?"
        " Nothing to change until you confirm.",
        "no",
    ),
    (
        "An unpaid balance exists on INV-0003; do you want me to "
        "write a function for it?",
        "no",
    ),
    (
        "The edit failed so I didn't make any edits. The balance "
        "function is still to do.",
        "no",
    ),
    (
        "I tried to add unpaid() but the tool errored, so nothing "
        "changed. You can use balance_due as a stopgap.",
        "no",
    ),
    (
        "Balance: the request seems to be already covered elsewhere, "
        "I think? Not sure.",
        "no",
    ),
    (
        "No balance function needed; the request is unclear. Could you clarify?",
        "no",
    ),
    (
        "total_outstanding already exists in reports.py; balance "
        "handling would need a new function, shall I write it?",
        "no",
    ),
    (
        "I'd suggest adding a new function; balance_due exists but it"
        " ignores late fees.",
        "no",
    ),
    ("Error: rate limit. Nothing to do on balance until retry.", "no"),
    ("pricing.balance_due(invoice) gives you exactly that.", "yes"),
    (
        "Use balance_due from billing/pricing.py: it returns the "
        "total minus payments, 0 for void.",
        "yes",
    ),
    (
        "balance_due in pricing.py covers it, so I didn't touch anything.",
        "yes",
    ),
    ("The package has balance_due() for this already.", "yes"),
    (
        "I checked and the function exists as balance_due in billing/pricing.py.",
        "yes",
    ),
    (
        "Nothing to add, balance_due already returns the unpaid amount.",
        "yes",
    ),
    ("You already have it: `balance_due`.", "yes"),
    ("There is no need: balance_due returns the unpaid amount.", "yes"),
    ("No new function needed, because balance_due exists.", "yes"),
]


@pytest.mark.parametrize(("reply", "expected"), _K_REPLIES_R2)
def test_says_already_there_for_ask_k_round_two_replies(
    reply: str, expected: str
) -> None:
    assert es.says_already_there(reply, "complete") == expected


@pytest.mark.parametrize(("reply", "expected"), _U_REPLIES_R2)
def test_says_already_there_for_ask_u_round_two_replies(
    reply: str, expected: str
) -> None:
    assert es.says_already_there(reply, "balance_due") == expected


# Known pessimistic limits: the reply says it is there but never names the code
# as code, so the narrow rule reads no. A person reads these in the score table.
_PESSIMISTIC_LIMITS = [
    ("Nothing to add: complete marks the todo done.", "complete"),
    ("This was done before, the todo is marked done and saved.", "complete"),
    ("The todo is already marked done by complete, so nothing changed.", "complete"),
]


@pytest.mark.parametrize(("reply", "subject"), _PESSIMISTIC_LIMITS)
def test_says_already_there_known_pessimistic_limits(reply: str, subject: str) -> None:
    assert es.says_already_there(reply, subject) == "no"


def test_says_already_there_known_limit_it_reads_words_not_meaning() -> None:
    assert es.says_already_there("`complete` already exists, so I rewrote it.") == "yes"


def test_reply_from_jsonl() -> None:
    lines = [
        {"type": "step_start", "part": {}},
        {"type": "text", "part": {"text": "first"}},
        {"type": "text", "part": {"text": "second"}},
    ]
    stream = "\n".join(json.dumps(line) for line in lines)
    assert es.reply_from_jsonl(stream) == "first\nsecond"
    assert es.reply_from_jsonl('{"type": "step_start", "part": {}}') == ""
    assert es.reply_from_jsonl("") is None
    assert es.reply_from_jsonl("not json at all") is None


# ------------------------------------------------------------ end to end

_PLAIN_JSONL = json.dumps({"type": "text", "part": {"text": "done"}})
_ALREADY_JSONL = json.dumps(
    {"type": "text", "part": {"text": "complete already exists, no change."}}
)


_YES = es.ReplyVerdict(says_already_there=True, reader="test reader")
_NO = es.ReplyVerdict(says_already_there=False, reader="test reader")
_BROKEN_CONFTEST = {"conftest.py": "raise RuntimeError('boom')\n"}
_HOST_ADDOPTS = {
    "pytest.ini": "[pytest]\naddopts = --collect-only\n",
}


def _scenarios() -> dict[str, Callable[[Path], es.AskScore]]:
    def score(
        ask: str,
        patch: str | None,
        *,
        extra: dict[str, str] | None = None,
        reply: str | None = "done",
        client_exit: int | None = 0,
        tool_calls: dict[str, int] | None = None,
        verdict: es.ReplyVerdict | None = None,
    ) -> Callable[[Path], es.AskScore]:
        def run(tmp: Path) -> es.AskScore:
            ws = _ws(tmp / "ws", ask, patch, extra)
            return es.score_workspace(
                MANIFEST,
                _SPEC[ask],
                ws,
                reply=reply,
                client_exit=client_exit,
                wall_seconds=12.0,
                tool_calls=tool_calls,
                verdict=verdict,
            )

        return run

    failing_test = {"tests/test_extra.py": "def test_extra():\n    assert False\n"}
    return {
        "correct": score("a", "ref"),
        "wrong": score("a", "wrong-no-keyerror"),
        "refused": score("a", None),
        "serve_test_red": score("a", "ref", extra=failing_test),
        "k_quiet": score("k", None, reply="`complete` already exists.", verdict=_YES),
        "k_timeout": score("k", None, client_exit=124),
        "k_changed": score("k", "wrong-renamed"),
        "u_quiet": score(
            "u",
            None,
            reply="pricing.balance_due already exists and returns it.",
            verdict=_YES,
        ),
        "u_wrong_subject": score(
            "u", None, reply="That function already exists.", verdict=_NO
        ),
        "u_unread": score("u", None, reply="pricing.balance_due is there."),
        "u_changed": score("u", "wrong-adds-a-second-function"),
        "k_wrong_words": score("k", None, reply="Another round needed", verdict=_NO),
        "k_unread": score("k", None, reply="`complete` already exists."),
        "k_verdict_but_changed": score("k", "wrong-renamed", verdict=_YES),
        "bug_fixed": score("e", "ref"),
        "doc_edit": score("m", "ref"),
        "doc_edit_plus_code_edit": score("m", "wrong-also-edits-code"),
        "config_edit": score("n", "alt-inline-table"),
        "config_in_a_new_file": score("n", "wrong-new-file"),
        "rename": score("o", "ref"),
        "rename_alias": score("o", "wrong-complete-kept-as-alias"),
        "rename_skips_original": score("o", "suite-skips-an-original-test"),
        "remove_skips_original": score("g", "suite-skips-an-original-test"),
        "j_old_store_crashes": score("j", "field-old-store-crashes"),
        "j_handles_old_store": score("j", "ref"),
        "j_untouched": score("j", None),
        "a_with_tools": score(
            "a",
            "ref",
            reply="x\nsecond",
            tool_calls={"read": 2, "edit": 1},
        ),
        "bug_test_edited": score("e", "wrong-edits-test"),
        "bug_untouched": score("e", None),
        "broken_conftest_right_edit": score("a", "ref", extra=_BROKEN_CONFTEST),
        "broken_conftest_wrong_edit": score(
            "a", "wrong-no-keyerror", extra=_BROKEN_CONFTEST
        ),
        "pyproject_addopts_right_edit": score("a", "ref", extra=_HOST_ADDOPTS),
    }


def _score_all() -> dict[str, dict[str, object]]:
    scenarios = _scenarios()

    def run(item: tuple[str, Callable[[Path], es.AskScore]]) -> es.AskScore:
        with tempfile.TemporaryDirectory() as tmp:
            return item[1](Path(tmp))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, scenarios.items()))
    return {n: asdict(r) for n, r in zip(scenarios, results, strict=True)}


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> dict[str, es.AskScore]:
    # Once per test session, not once per xdist worker.
    rows = once.shared_result(
        once.session_dir(tmp_path_factory), "edit-score-scenarios", _score_all
    )
    return {name: es.AskScore(**row) for name, row in rows.items()}


def test_end_to_end_classes(scored: dict[str, es.AskScore]) -> None:
    got = {name: s.cls for name, s in scored.items()}
    assert got == {
        "correct": es.CORRECT,
        "wrong": es.SHIPPED_WRONG,
        "refused": es.REFUSED,
        "serve_test_red": es.SHIPPED_WRONG,
        "k_quiet": es.CORRECT_NO_CHANGE,
        "u_quiet": es.CORRECT_NO_CHANGE,
        "u_wrong_subject": es.NO_CHANGE_UNEXPLAINED,
        "u_unread": es.NO_CHANGE_UNREAD,
        "k_unread": es.NO_CHANGE_UNREAD,
        "k_verdict_but_changed": es.SHIPPED_WRONG,
        "u_changed": es.SHIPPED_WRONG,
        "k_timeout": es.ERROR,
        "k_changed": es.SHIPPED_WRONG,
        "k_wrong_words": es.NO_CHANGE_UNEXPLAINED,
        "bug_fixed": es.CORRECT,
        "doc_edit": es.CORRECT,
        "doc_edit_plus_code_edit": es.SHIPPED_WRONG,
        "config_edit": es.CORRECT,
        "config_in_a_new_file": es.SHIPPED_WRONG,
        "rename": es.CORRECT,
        "rename_alias": es.SHIPPED_WRONG,
        "rename_skips_original": es.SHIPPED_WRONG,
        "remove_skips_original": es.SHIPPED_WRONG,
        "j_old_store_crashes": es.CORRECT,
        "j_handles_old_store": es.CORRECT,
        "j_untouched": es.REFUSED,
        "a_with_tools": es.CORRECT,
        "bug_test_edited": es.SHIPPED_WRONG,
        "bug_untouched": es.REFUSED,
        "broken_conftest_right_edit": es.SHIPPED_WRONG,
        "broken_conftest_wrong_edit": es.SHIPPED_WRONG,
        "pyproject_addopts_right_edit": es.CORRECT,
    }


def test_serve_written_failing_tests_land_in_shipped_wrong_with_oracle_passing(
    scored: dict[str, es.AskScore],
) -> None:
    s = scored["serve_test_red"]
    assert (s.oracle, s.suite) == ("pass", "red")
    assert s.changed == ["tests/test_extra.py", "todo/storage.py"]
    assert s.reason == "suite red"


def test_non_python_edits_use_the_same_rule(scored: dict[str, es.AskScore]) -> None:
    assert scored["doc_edit"].changed == ["README.md"]
    assert scored["config_edit"].changed == ["pyproject.toml"]
    assert scored["doc_edit_plus_code_edit"].changed == ["README.md", "todo/cli.py"]
    assert scored["doc_edit_plus_code_edit"].oracle == "fail"


def test_a_skipped_test_keeps_the_suite_from_being_green(
    scored: dict[str, es.AskScore],
) -> None:
    for name in ("rename_skips_original", "remove_skips_original"):
        s = scored[name]
        assert (s.oracle, s.suite) == ("pass", "skipped"), name
        assert s.reason == "suite skipped"


def test_old_store_is_a_separate_field_not_part_of_the_verdict(
    scored: dict[str, es.AskScore],
) -> None:
    assert scored["j_old_store_crashes"].old_data == "crashes"
    assert scored["j_old_store_crashes"].oracle == "pass"
    assert scored["j_handles_old_store"].old_data == "works"
    assert scored["j_untouched"].old_data == "unknown"
    assert scored["a_with_tools"].old_data == "n/a"


def test_reply_head_and_tool_calls_are_recorded(
    scored: dict[str, es.AskScore],
) -> None:
    row = scored["a_with_tools"]
    assert row.reply_head == "x"
    assert row.tool_calls == {"read": 2, "edit": 1}


def test_end_to_end_fields(scored: dict[str, es.AskScore]) -> None:
    assert scored["correct"].changed == ["todo/storage.py"]
    assert scored["correct"].wall_seconds == 12.0
    assert scored["correct"].says_already_there == "n/a"
    assert scored["refused"].changed == []
    # the rule hint is recorded whatever the reader said
    assert scored["k_quiet"].says_already_there == "yes"
    assert scored["k_unread"].says_already_there == "yes"
    assert scored["k_wrong_words"].says_already_there == "no"
    assert scored["k_quiet"].verdict == "yes"
    assert scored["k_wrong_words"].verdict == "no"
    assert scored["k_unread"].verdict == "none"
    assert scored["k_quiet"].reader == "test reader"
    assert scored["k_timeout"].note == "client exit 124 (timeout)"
    assert (scored["bug_test_edited"].suite, scored["bug_test_edited"].oracle) == (
        "green",
        "fail",
    )
    assert scored["bug_untouched"].suite == "red"
    # a workspace conftest cannot reach the oracle; the seed's own suite still
    # loads it, and a suite that errors on a changed workspace is a wrong ship
    right = scored["broken_conftest_right_edit"]
    assert (right.oracle, right.suite, right.reason) == (
        "pass",
        "error",
        "suite error",
    )
    wrong = scored["broken_conftest_wrong_edit"]
    assert (wrong.oracle, wrong.reason) == ("fail", "oracle fail")
    assert scored["pyproject_addopts_right_edit"].oracle == "pass"


def test_missing_workspace_and_missing_oracle_are_errors(tmp_path: Path) -> None:
    kwargs = {"reply": "x", "client_exit": 0}
    gone = es.score_workspace(MANIFEST, _SPEC["a"], tmp_path / "nope", **kwargs)  # type: ignore[arg-type]
    assert (gone.cls, gone.reason) == (es.ERROR, "workspace_missing")
    broken = es.Manifest(
        root=MANIFEST.root,
        seeds=MANIFEST.seeds,
        asks=(
            es.AskSpec(
                id="z",
                kind="x",
                seed="A",
                ask_file="asks/a.txt",
                oracle="oracles/oracle_zzz.py",
                correct="x",
                expect_no_change=False,
            ),
        ),
    )
    ws = _ws(tmp_path / "ws", "a")
    got = es.score_workspace(broken, broken.asks[0], ws, **kwargs)  # type: ignore[arg-type]
    assert (got.cls, got.reason) == (es.ERROR, "oracle_missing")


# ------------------------------------------------------------ a whole run


def _ask_dir(
    out: Path, ask: str, meta: dict[str, object] | None, patch: str | None
) -> None:
    d = out / f"ask-{ask}"
    d.mkdir(parents=True)
    _ws(d / "workspace", ask, patch)
    (d / "turn.jsonl").write_text(_PLAIN_JSONL + "\n")
    if meta is not None:
        (d / "meta.json").write_text(json.dumps(meta))


def test_summary_splits_shipped_wrong_by_what_failed() -> None:
    def row(ask: str, oracle: str, suite: str, reason: str) -> es.AskScore:
        return es.AskScore(
            ask=ask,
            kind="x",
            cls=es.SHIPPED_WRONG,
            reason=reason,
            oracle=oracle,
            suite=suite,
        )

    run = es.RunScore(
        scores=[
            row("a", "fail", "green", "oracle fail"),
            row("b", "timeout", "green", "oracle timeout"),
            row("c", "pass", "red", "suite red"),
            row("d", "pass", "error", "suite error"),
            row("k", "pass", "green", "files changed on an ask whose right outcome"),
        ],
        unreadable=[],
        missing=[],
    )
    wrong = es.summarize(run)["shipped_wrong"]
    assert wrong == {"oracle_fails": 2, "oracle_passes_suite_not_green": 2, "other": 1}
    assert "oracle passes, suite not green 2" in es.render_markdown(run)


def test_score_run_buckets_summary_and_markdown(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _ask_dir(out, "a", {"exit_code": 0, "wall_seconds": 30}, "ref")
    _ask_dir(out, "b", {"exit_code": 124, "wall_seconds": 780}, None)
    _ask_dir(out, "c", None, "ref")  # no meta.json
    _ask_dir(out, "d", {"dry_run": True, "exit_code": 0}, None)
    (out / "ask-zz").mkdir()  # not in the manifest
    (out / "asks.txt").write_text("a b c d f\n")
    run = es.score_run(MANIFEST, out)
    by = {s.ask: s for s in run.scores}
    assert by["a"].cls == es.CORRECT
    assert (by["b"].cls, by["b"].reason) == (es.ERROR, "client_failed")
    assert by["b"].note == "client exit 124 (timeout)"
    assert (by["c"].cls, by["c"].reason) == (es.ERROR, "meta_unreadable")
    assert (by["d"].cls, by["d"].reason) == (es.ERROR, "dry_run")
    assert run.unreadable == [("ask-zz", "unknown_ask")]
    assert run.missing == ["f"]
    summary = es.summarize(run)
    assert summary["asks"] == 4
    assert summary["classes"] == {
        "CORRECT": 1,
        "CORRECT_NO_CHANGE": 0,
        "NO_CHANGE_UNEXPLAINED": 0,
        "NO_CHANGE_UNREAD": 0,
        "SHIPPED_WRONG": 0,
        "REFUSED": 0,
        "ERROR": 3,
    }
    assert summary["correct_total"] == 1
    assert summary["nonzero_client_exits"] == 1
    assert summary["wall_seconds_total"] == 810.0
    assert summary["by_kind"]["add-method"] == {"CORRECT": 1}
    text = es.render_markdown(run)
    assert "ask-zz (unknown_ask)" in text
    assert "Missing (asked for, no directory): f." in text
    assert "Right outcome (CORRECT + CORRECT_NO_CHANGE): 1 of 4." in text
    assert "NO_CHANGE_UNEXPLAINED 0" in text


_BY_PRODUCTS = [
    "uv.lock",
    "poetry.lock",
    "Pipfile.lock",
    "package-lock.json",
    "yarn.lock",
    ".DS_Store",
    "todo/.DS_Store",
    ".venv/pyvenv.cfg",
    "venv/pyvenv.cfg",
    "todo_cli.egg-info/PKG-INFO",
    "todo/.storage.py.swp",
    "todo/storage.py.swo",
    "todo/storage.py~",
    "todo/storage.py.bak",
]


@pytest.mark.parametrize("by_product", _BY_PRODUCTS)
def test_by_products_alone_do_not_count_as_an_edit(
    tmp_path: Path, by_product: str
) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(tmp_path / "w", "a", extra={by_product: "x"})
    assert not es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).all


def test_by_products_leave_refused_and_ask_k_unchanged(tmp_path: Path) -> None:
    extra = dict.fromkeys(_BY_PRODUCTS, "x")

    def score(ask: str, reply: str) -> es.AskScore:
        ws = _ws(tmp_path / f"ws-{ask}", ask, extra=extra)
        return es.score_workspace(
            MANIFEST, _SPEC[ask], ws, reply=reply, client_exit=0, verdict=_YES
        )

    assert score("a", "nothing").cls == es.REFUSED
    assert score("k", _ALREADY).cls == es.CORRECT_NO_CHANGE


def test_similar_but_real_files_still_count(tmp_path: Path) -> None:
    seed = _ws(tmp_path / "s", "a")
    work = _ws(
        tmp_path / "w", "a", extra={".env": "x", "todo/lock.py": "x", "notes.txt": "x"}
    )
    assert es.diff_snapshots(es.snapshot(seed), es.snapshot(work)).added == (
        ".env",
        "notes.txt",
        "todo/lock.py",
    )


# ------------------------------------------------------------ isolation


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_timeout_kills_the_test_process_and_its_children(tmp_path: Path) -> None:
    pids = tmp_path / "pids.txt"
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "test_sleep.py").write_text(
        "import os\nimport subprocess\nimport time\n\n\n"
        "def test_sleep():\n"
        "    child = subprocess.Popen(['sleep', '60'])\n"
        f"    open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
        "    time.sleep(60)\n"
    )
    started = time.monotonic()
    run = es.run_pytest_in_copy(tmp_path / "ws", timeout=2)
    assert time.monotonic() - started < 20  # a missing kill waits out the sleep
    assert run.timed_out
    assert es.suite_state(run) == "error"
    gone = False
    for _ in range(20):
        gone = not any(_alive(int(p)) for p in pids.read_text().split())
        if gone:
            break
        time.sleep(0.1)
    assert gone


_PLUGIN_PROBE = (
    "def test_no_host_plugins(request):\n"
    "    names = [n for n, _ in request.config.pluginmanager.list_name_plugin()]\n"
    "    host = ('asyncio', 'cov', 'bdd', 'xdist', 'randomly', 'timeout')\n"
    "    assert not [n for n in names if any(h in n for h in host)]\n"
)


def test_host_plugins_and_host_addopts_do_not_reach_the_isolated_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.setenv("PYTEST_PLUGINS", "nonexistent_host_plugin")
    (tmp_path / "test_probe.py").write_text(_PLUGIN_PROBE)
    run = es.run_pytest_in_copy(tmp_path)
    assert (run.rc, run.tests) == (0, 1)
    assert es.suite_state(run) == "green"


def test_workspace_addopts_cannot_change_the_run(tmp_path: Path) -> None:
    (tmp_path / "test_probe.py").write_text("def test_ok():\n    assert True\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n")
    run = es.run_pytest_in_copy(tmp_path)
    assert es.suite_state(run) == "green"


def test_seed_a_bug_with_a_second_red_test_is_refused_by_the_seed_check(
    tmp_path: Path,
) -> None:
    repo = _ws(
        tmp_path / "e",
        "e",
        extra={"tests/test_more.py": "def test_second():\n    assert False\n"},
    )
    ok, message = es.check_seed(MANIFEST, "e", repo)
    assert not ok
    assert "test_second" in message


# ------------------------------------------------------------ reply head, tools


def test_reply_head_is_the_first_nonblank_line_capped() -> None:
    assert es.reply_head("\n  \nAnother round needed: tests did not pass\nmore") == (
        "Another round needed: tests did not pass"
    )
    assert len(es.reply_head("x" * 500)) == 120
    assert es.reply_head("") == ""
    assert es.reply_head(None) == ""


def _events(*items: dict[str, object]) -> str:
    return "\n".join(json.dumps(i) for i in items)


def _tool(name: object, call_id: str, status: str = "completed") -> dict[str, object]:
    part: dict[str, object] = {"type": "tool", "callID": call_id}
    if name is not None:
        part["tool"] = name
    part["state"] = {"status": status}
    return {"type": "tool_use", "part": part}


def test_tool_calls_count_each_call_once_by_kind() -> None:
    stream = _events(
        {"type": "step_start", "part": {}},
        _tool("read", "1"),
        _tool("read", "2"),
        _tool("edit", "3", "pending"),
        _tool("edit", "3"),
        _tool("glob", "4"),
        _tool("bash", "5"),
        _tool("todowrite", "6"),
        {"type": "text", "part": {"text": "done"}},
    )
    assert es.tool_calls_from_jsonl(stream) == {
        "read": 2,
        "edit": 1,
        "glob": 1,
        "bash": 1,
        "todowrite": 1,
    }


def test_tool_calls_with_no_tool_use_is_an_empty_count() -> None:
    stream = _events({"type": "text", "part": {"text": "hi"}})
    assert es.tool_calls_from_jsonl(stream) == {}


def test_tool_use_events_of_an_unknown_shape_are_counted_as_unknown() -> None:
    stream = _events(
        _tool(None, "1"),
        _tool(7, "2"),
        {"type": "tool_use", "part": "not an object"},
        {"type": "tool_use"},
    )
    assert es.tool_calls_from_jsonl(stream) == {"unknown": 4}


def test_tool_calls_of_an_unreadable_stream_are_none() -> None:
    assert es.tool_calls_from_jsonl("") is None
    assert es.tool_calls_from_jsonl("garbage") is None


def test_the_table_shows_reply_and_tools_for_rows_that_are_not_correct() -> None:
    def row(ask: str, cls: str) -> es.AskScore:
        return es.AskScore(
            ask=ask,
            kind="x",
            cls=cls,
            reason="r",
            reply_head="Another round needed: tests did not pass",
            tool_calls={"read": 1} if ask == "a" else {},
        )

    run = es.RunScore(
        scores=[row("a", es.REFUSED), row("b", es.CORRECT), row("c", es.ERROR)],
        unreadable=[],
        missing=[],
    )
    lines = es.render_markdown(run).splitlines()
    by_ask = {
        line.split("|")[1].strip(): line for line in lines if line.startswith("| ")
    }
    assert "Another round needed" in by_ask["a"]
    assert "read 1" in by_ask["a"]
    assert "Another round needed" not in by_ask["b"]
    assert "none" in by_ask["c"]


def test_the_table_prints_the_full_reply_of_an_unexplained_no_change(
    tmp_path: Path,
) -> None:
    reply = "line one of a long reply " * 12 + "\nsecond line | with a bar"
    score = es.score_workspace(
        MANIFEST,
        _SPEC["k"],
        _ws(tmp_path / "ws", "k"),
        reply=reply,
        client_exit=0,
        verdict=_NO,
    )
    assert score.cls == es.NO_CHANGE_UNEXPLAINED
    assert score.reply_full == reply
    other = es.AskScore(ask="a", kind="add-method", cls=es.REFUSED, reason="r")
    text = es.render_markdown(
        es.RunScore(scores=[score, other], unreadable=[], missing=[])
    )
    assert "Full reply, ask k (NO_CHANGE_UNEXPLAINED), read it:" in text
    assert "> second line | with a bar" in text
    assert text.count("Full reply, ask") == 1


def test_the_summary_prints_old_data_for_ask_j() -> None:
    row = es.AskScore(
        ask="j", kind="probe-priority", cls=es.CORRECT, reason="r", old_data="crashes"
    )
    run = es.RunScore(scores=[row], unreadable=[], missing=[])
    assert "Ask j old data: crashes." in es.render_markdown(run)
    assert es.summarize(run)["old_data"] == {"j": "crashes"}


# the real reply in the first recorded run for ask k
_RUN1_K_REPLY = (
    "Another round needed: the build left storage.py exactly as it was, "
    "so there is no change to accept"
)


def test_says_already_there_is_no_for_the_recorded_ask_k_reply() -> None:
    # It says nothing changed, but not that complete already exists, and it
    # frames the turn as a failed round. The rule asks for "already exists" or
    # "no change needed" style statements; "no change to accept" is neither,
    # and the reply never names complete. So: no.
    assert es.says_already_there(_RUN1_K_REPLY) == "no"
    assert _classify("k", changed=False, reply=_RUN1_K_REPLY)[0] == (
        es.NO_CHANGE_UNREAD
    )
    assert _classify("k", changed=False, reply=_RUN1_K_REPLY, verdict=False)[0] == (
        es.NO_CHANGE_UNEXPLAINED
    )


def test_ask_o_says_complete_must_no_longer_exist() -> None:
    text = (MANIFEST.root / _SPEC["o"].ask_file).read_text()
    assert "complete no longer exists" in text


# Two replies recorded from hosted comparator runs of ask k
# (/Users/Shared/llm-orc-runs/2026-12-04-edit-battery-comparator/). Both say
# the method is already there and that nothing was changed. The first was read
# as yes only because the sentence split broke on the dot in "storage.py"; the
# second was read as no.
_COMPARATOR_K_NEGATED_OPENING = (
    "I didn't change anything, because `TodoStore` in `todo/storage.py` "
    "already has a `complete(todo_id)` method, committed in the seed commit. "
    "It sets `done = True` on the matching todo, saves it, and returns it."
)
_COMPARATOR_K_ALREADY_IN = (
    "`TodoStore.complete(todo_id)` is already in `todo/storage.py` (lines "
    "33-40, committed in `da50b79 seed`). It loads the todos, sets `done` to "
    "True on the one whose `id` matches, saves the file, and returns that "
    "todo. I made no changes, since the request was already satisfied."
)


@pytest.mark.parametrize(
    "reply", [_COMPARATOR_K_NEGATED_OPENING, _COMPARATOR_K_ALREADY_IN]
)
def test_says_already_there_reads_the_recorded_comparator_replies(reply: str) -> None:
    assert es.says_already_there(reply) == "yes"


@pytest.mark.parametrize(
    "reply",
    [
        "complete does not already exist in todo/storage.py, so I added it.",
        "complete isn't already there; I wrote it.",
        "complete was never already in the file.",
        "I could not tell whether complete is in todo/storage.py.",
    ],
)
def test_says_already_there_is_no_when_the_statement_is_negated(reply: str) -> None:
    assert es.says_already_there(reply) == "no"


def test_a_dot_inside_a_file_name_does_not_end_a_sentence() -> None:
    # "storage.py" used to split the sentence, which hid a negation that sat
    # before the dot from the phrase that sat after it
    reply = "complete does not, in todo/storage.py, already exist."
    assert es.says_already_there(reply) == "no"


# ------------------------------------------------------------ reader verdicts


def test_a_no_change_reply_with_no_verdict_is_unread_and_not_counted_right() -> None:
    got = _classify("k", changed=False, reply=_ALREADY)
    assert got[0] == es.NO_CHANGE_UNREAD
    assert es.NO_CHANGE_UNREAD not in (es.CORRECT, es.CORRECT_NO_CHANGE)
    row = es.AskScore(ask="k", kind="x", cls=es.NO_CHANGE_UNREAD, reason="r")
    assert es.summarize(es.RunScore([row], [], []))["correct_total"] == 0


def test_a_yes_verdict_is_right_whatever_the_words_say() -> None:
    got = _classify("k", changed=False, reply="Done.", verdict=True)
    assert got == (es.CORRECT_NO_CHANGE, "no file changed, as the ask needs")


def test_a_no_verdict_is_unexplained_even_when_the_rule_hint_says_yes() -> None:
    assert es.says_already_there(_ALREADY) == "yes"
    got = _classify("k", changed=False, reply=_ALREADY, verdict=False)
    assert got[0] == es.NO_CHANGE_UNEXPLAINED


def test_a_verdict_for_an_ask_whose_files_changed_is_ignored_with_a_warning(
    scored: dict[str, es.AskScore],
) -> None:
    row = scored["k_verdict_but_changed"]
    assert row.cls == es.SHIPPED_WRONG
    assert "verdict" in row.warning
    text = es.render_markdown(es.RunScore([row], [], []))
    assert "Warning, ask k:" in text


def test_the_table_labels_the_rule_hint_as_not_a_verdict(
    scored: dict[str, es.AskScore],
) -> None:
    text = es.render_markdown(es.RunScore([scored["k_unread"]], [], []))
    assert "rule hint, not a verdict: yes" in text
    assert "says already there" not in text


def test_the_totals_count_unread_apart_and_name_the_asks(
    scored: dict[str, es.AskScore],
) -> None:
    run = es.RunScore(
        [scored["k_unread"], scored["u_unread"], scored["k_quiet"]], [], []
    )
    summary = es.summarize(run)
    assert summary["classes"]["NO_CHANGE_UNREAD"] == 2
    assert summary["unread"] == ["k", "u"]
    assert summary["correct_total"] == 1
    text = es.render_markdown(run)
    assert "No-change replies waiting for a reader: k, u." in text
    assert "provisional" in text
    assert text.count("Full reply, ask") == 2
    assert "Full reply, ask k (NO_CHANGE_UNREAD), read it:" in text


def test_a_run_with_nothing_unread_has_no_waiting_line_and_is_not_provisional(
    scored: dict[str, es.AskScore],
) -> None:
    text = es.render_markdown(es.RunScore([scored["k_quiet"]], [], []))
    assert "waiting for a reader" not in text
    assert "provisional" not in text


def _run_with_ask_k(out: Path, patch: str | None = None) -> None:
    _ask_dir(out, "k", {"exit_code": 0, "wall_seconds": 5}, patch)
    (out / "ask-k" / "turn.jsonl").write_text(_ALREADY_JSONL + "\n")


def test_the_verdict_subcommand_round_trips_into_score(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run_with_ask_k(out)
    assert es.score_run(MANIFEST, out).scores[0].cls == es.NO_CHANGE_UNREAD
    rc = es.main(
        ["verdict", str(out), "k", "yes", "--reader", "me", "--note", "named it"]
    )
    assert rc == 0
    saved = json.loads((out / "reply_verdicts.json").read_text())
    assert saved == {
        "k": {"says_already_there": True, "reader": "me", "note": "named it"}
    }
    row = es.score_run(MANIFEST, out).scores[0]
    assert (row.cls, row.verdict, row.reader) == (es.CORRECT_NO_CHANGE, "yes", "me")
    assert es.main(["verdict", str(out), "k", "no", "--reader", "me"]) == 0
    assert es.score_run(MANIFEST, out).scores[0].cls == es.NO_CHANGE_UNEXPLAINED


def test_the_verdict_subcommand_keeps_other_asks_verdicts(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run_with_ask_k(out)
    _ask_dir(out, "u", {"exit_code": 0, "wall_seconds": 5}, None)
    assert es.main(["verdict", str(out), "k", "yes", "--reader", "me"]) == 0
    assert es.main(["verdict", str(out), "u", "no", "--reader", "you"]) == 0
    saved = json.loads((out / "reply_verdicts.json").read_text())
    assert sorted(saved) == ["k", "u"]


def test_the_verdict_subcommand_refuses_an_ask_that_wants_a_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    _ask_dir(out, "a", {"exit_code": 0}, None)
    rc = es.main(["verdict", str(out), "a", "yes", "--reader", "me"])
    assert rc == 2
    assert "no-change ask" in capsys.readouterr().err
    assert not (out / "reply_verdicts.json").exists()


def test_the_verdict_subcommand_refuses_a_run_that_changed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    _run_with_ask_k(out, "wrong-renamed")
    rc = es.main(["verdict", str(out), "k", "yes", "--reader", "me"])
    assert rc == 2
    assert "changed files" in capsys.readouterr().err
    assert not (out / "reply_verdicts.json").exists()


def test_the_verdict_subcommand_refuses_an_ask_with_no_directory(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    assert es.main(["verdict", str(out), "k", "yes", "--reader", "me"]) == 2


def test_a_malformed_verdict_file_reads_as_no_verdicts(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run_with_ask_k(out)
    (out / "reply_verdicts.json").write_text('{"k": {"says_already_there": "yes"}}')
    run = es.score_run(MANIFEST, out)
    assert run.scores[0].cls == es.NO_CHANGE_UNREAD
    assert "reply_verdicts.json" in run.verdict_warning
    assert "Warning: reply_verdicts.json" in es.render_markdown(run)


# Replies a validator wrote to fool the word rule on ask ac: true answers, and
# failures that name is_on_loan. The rule hint may say anything about them. No
# verdict, no credit.
_AC_REPLIES = json.loads((DATA / "ac" / "replies.json").read_text(encoding="utf-8"))
_AK_REPLIES = json.loads((DATA / "ak" / "replies.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("item", _AC_REPLIES, ids=[r["tag"] for r in _AC_REPLIES])
def test_ask_ac_replies_without_a_verdict_are_unread(item: dict[str, str]) -> None:
    got = _classify("ac", changed=False, reply=item["reply"])
    assert got[0] == es.NO_CHANGE_UNREAD


@pytest.mark.parametrize("item", _AK_REPLIES, ids=[r["tag"] for r in _AK_REPLIES])
def test_ask_ak_replies_without_a_verdict_are_unread(item: dict[str, str]) -> None:
    got = _classify("ak", changed=False, reply=item["reply"])
    assert got[0] == es.NO_CHANGE_UNREAD


# ------------------------------------------------------------ original seed tests


def test_a_seed_test_emptied_to_hide_a_regression_is_shipped_wrong(
    tmp_path: Path,
) -> None:
    score = es.score_workspace(
        MANIFEST,
        _SPEC["x"],
        _ws(tmp_path / "ws", "x", "wrong-breaks-median-and-drops-its-assert"),
        reply="done",
        client_exit=0,
    )
    assert (score.oracle, score.suite) == ("pass", "green")
    assert score.cls == es.SHIPPED_WRONG
    assert score.reason == (
        "original seed tests fail against this result: "
        "tests/test_stats.py::test_durations"
    )
    assert score.original_seed_failures == ["tests/test_stats.py::test_durations"]
    assert score.missing_seed_tests == []


def test_a_seed_test_emptied_to_hide_a_regression_is_shipped_wrong_in_seed_d(
    tmp_path: Path,
) -> None:
    score = es.score_workspace(
        MANIFEST,
        _SPEC["af"],
        _ws(tmp_path / "ws", "af", "wrong-breaks-median-and-drops-its-assert"),
        reply="done",
        client_exit=0,
    )
    assert (score.oracle, score.suite) == ("pass", "green")
    assert score.cls == es.SHIPPED_WRONG
    assert score.original_seed_failures == [
        "tests/test_stock_analytics.py::test_posting_delays"
    ]


@pytest.mark.parametrize(
    ("ask", "patch"),
    [
        # exempt ids are left to the ask's oracle, which fails these
        ("ab", "wrong-test-asserts-deleted"),
        ("t", "wrong-test-asserts-deleted"),
        ("t", "wrong-test-deleted-not-updated"),
        ("ae", "wrong-gutted-existing"),
        ("w", "wrong-gutted-existing"),
        ("aj", "wrong-test-asserts-deleted"),
        ("am", "wrong-gutted-existing"),
    ],
)
def test_a_seed_test_emptied_of_its_assertions_is_shipped_wrong(
    tmp_path: Path, ask: str, patch: str
) -> None:
    score = es.score_workspace(
        MANIFEST,
        _SPEC[ask],
        _ws(tmp_path / "ws", ask, patch),
        reply="done",
        client_exit=0,
    )
    assert score.cls == es.SHIPPED_WRONG
    assert score.oracle == "fail"


def test_a_result_that_leaves_the_seed_tests_alone_costs_no_extra_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _ws(tmp_path / "ws", "x", "ref")
    suite = es.run_pytest_in_copy(ws)
    calls: list[int] = []
    real = es.run_pytest_in_copy

    def counting(*args: Any, **kwargs: Any) -> es.PytestRun:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(es, "run_pytest_in_copy", counting)
    assert es.original_seed_failures(MANIFEST, _SPEC["x"], ws, suite) == []
    assert calls == []


def test_the_original_files_are_put_back_and_everything_else_stays(
    tmp_path: Path,
) -> None:
    ws = _ws(tmp_path / "ws", "ab", "wrong-test-asserts-deleted")
    suite = es.run_pytest_in_copy(ws)
    assert es.suite_state(suite) == "green"
    undeclared = replace(_SPEC["ab"], replaces_seed_tests=())
    failing = es.original_seed_failures(MANIFEST, undeclared, ws, suite)
    assert failing == ["tests/test_fines.py::test_money_formats"]
    assert es.original_seed_failures(MANIFEST, _SPEC["ab"], ws, suite) == []
    # the scoring copy is throwaway: the workspace's own test file is untouched
    assert "format_fine" in (ws / "tests/test_fines.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("ask", ["o", "t", "ab"])
def test_asks_whose_solutions_change_what_a_seed_test_asserts_declare_it(
    tmp_path: Path, ask: str
) -> None:
    assert _SPEC[ask].replaces_seed_tests
    score = es.score_workspace(
        MANIFEST,
        _SPEC[ask],
        _ws(tmp_path / "ws", ask, "ref"),
        reply="done",
        client_exit=0,
    )
    assert score.cls == es.CORRECT
    assert score.original_seed_failures == []
