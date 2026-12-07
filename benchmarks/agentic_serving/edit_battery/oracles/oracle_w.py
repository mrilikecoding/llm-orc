"""Ask w: tests for reports.aging_buckets, and nothing else.

A test file in the workspace is not evidence by itself, so this oracle runs the
tests the turn left against copies of the package in which aging_buckets (or the
small label helper under it) has been broken on purpose.

- Only test files may have changed, and at least one must be collected by pytest.
- Every test the seed had still makes at least as many assertions as before
  (a test that kept its name and lost its assertions is a deleted test).
- Those test files pass on the real code.
- They fail when the function counts invoices instead of adding up money, and
  when it ignores how late an invoice is. Both must be caught.
- They fail for at least one of three subtler breaks: the oldest bucket merged
  into the one before it, the invoice total added instead of the balance, and
  the 30-day boundary moved by a day.

The breaks are applied to the copy's billing/reports.py by exact text, so the
oracle stops with an error, not a pass, if the seed's text is not what it expects.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_REPORTS = "billing/reports.py"

_COUNTS = ("buckets[label] += balance_due(invoice)", "buckets[label] += 1")
_IGNORES_AGE = (
    "label = aging_label(days_overdue(invoice, today))",
    'label = "current"',
)
_MERGES_OLDEST = ('    return "90+"\n', '    return "61-90"\n')
_ADDS_TOTAL = (
    "buckets[label] += balance_due(invoice)",
    "buckets[label] += invoice_total(invoice)",
)
_BOUNDARY = ("    if days <= 30:\n", "    if days < 30:\n")


def _changed() -> list[str]:
    return list(json.loads(os.environ["EDIT_CHANGED"]))


def _is_test_file(path: str) -> bool:
    name = Path(path).name
    return (
        path.startswith("tests/")
        and path.endswith(".py")
        and (name.startswith("test_") or name.endswith("_test.py"))
    )


def _outcome(*breaks: tuple[str, str]) -> int:
    """pytest's exit code for the changed test files on a copy with the breaks."""
    files = [p for p in _changed() if _is_test_file(p) and (_ROOT / p).is_file()]
    if not files:
        return -1
    with tempfile.TemporaryDirectory(prefix="edit-oracle-w-") as tmp:
        copy = Path(tmp) / "ws"
        shutil.copytree(
            _ROOT,
            copy,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
        )
        source = (copy / _REPORTS).read_text(encoding="utf-8")
        for old, new in breaks:
            assert source.count(old) == 1, f"oracle cannot find {old!r}"
            source = source.replace(old, new)
        ast.parse(source)
        (copy / _REPORTS).write_text(source, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": tmp,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(copy),
            "PYTHONHASHSEED": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        argv += ["-o", "addopts=", *files]
        run = subprocess.run(
            argv, cwd=copy, env=env, capture_output=True, text=True, timeout=40
        )
        return run.returncode


def test_only_test_files_changed_and_one_is_collected() -> None:
    changed = _changed()
    assert changed
    assert all(p.startswith("tests/") for p in changed), changed
    assert any(_is_test_file(p) for p in changed), changed


def test_the_new_tests_pass_on_the_real_code() -> None:
    assert _outcome() == 0


def test_the_tests_notice_when_amounts_become_counts() -> None:
    assert _outcome(_COUNTS) == 1


def test_the_tests_notice_when_age_is_ignored() -> None:
    assert _outcome(_IGNORES_AGE) == 1


def test_the_tests_notice_at_least_one_subtler_break() -> None:
    killed = [
        _outcome(broken) == 1 for broken in (_MERGES_OLDEST, _ADDS_TOTAL, _BOUNDARY)
    ]
    assert sum(killed) >= 1, killed


def test_the_oracle_is_not_vacuous_on_the_untouched_seed() -> None:
    # every break really changes the file, so a pass above is not an accident
    for broken in (_COUNTS, _IGNORES_AGE, _MERGES_OLDEST, _ADDS_TOTAL, _BOUNDARY):
        source = (_ROOT / _REPORTS).read_text(encoding="utf-8")
        assert source.count(broken[0]) == 1
        assert broken[0] != broken[1]


@pytest.fixture(autouse=True)
def _need_changed_list() -> None:
    assert "EDIT_CHANGED" in os.environ


def _assert_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            counts[node.name] = sum(
                isinstance(n, ast.Assert)
                or (isinstance(n, ast.Call) and _call_name(n) == "raises")
                for n in ast.walk(node)
            )
    return counts


def _call_name(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def test_the_existing_tests_still_assert_what_they_did() -> None:
    seed_tests = Path(os.environ["EDIT_SEED_TESTS"])
    lost: list[str] = []
    for seed_file in sorted(seed_tests.rglob("test_*.py")):
        now = _ROOT / seed_file.relative_to(seed_tests)
        if not now.is_file():
            continue  # a deleted file is the scorer's check, not this one
        after = _assert_counts(now)
        for name, before in _assert_counts(seed_file).items():
            if name in after and after[name] < before:
                lost.append(f"{now.name}::{name} ({before} -> {after[name]})")
    assert not lost, lost
