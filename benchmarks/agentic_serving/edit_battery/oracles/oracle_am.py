"""Ask am: tests for analytics.posting_delay_buckets, and nothing else.

A test file in the workspace is not evidence by itself, so this oracle runs the
tests the turn left against copies of the package in which posting_delay_buckets
(or the small label helper under it) has been broken on purpose.

- Only test files may have changed, and at least one must be collected by pytest.
- Every test the seed had still makes at least as many assertions as before
  (a test that kept its name and lost its assertions is a deleted test).
- Those test files pass on the real code.
- They fail when the function adds up days instead of counting movements, and
  when it ignores how long a posting took. Both must be caught.
- They fail when the longest bucket is merged into the one before it, and when
  movements that are still unposted are counted.
- They fail for at least two of three edge breaks: 0 days counted as 1-2, the
  2-day edge moved by a day, and the 7-day edge moved by a day.

The breaks are applied to the copy's stockroom/analytics.py by exact text, so the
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
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(os.environ["EDIT_WORKSPACE"])
_STATS = "stockroom/analytics.py"

_SUMS_DAYS = ("        buckets[label] += 1\n", "        buckets[label] += days\n")
_IGNORES_DELAY = (
    "        label = delay_label(days)\n",
    '        label = "1-2"\n',
)
_MERGES_LONGEST = ('    return "8+"\n', '    return "3-7"\n')
_COUNTS_UNPOSTED = (
    "    for move in posted_moves(moves):\n",
    "    for move in moves:\n",
)
_EDGE_0_1 = ("    if days <= 0:\n", "    if days <= 1:\n")
_EDGE_2_3 = ("    if days <= 2:\n", "    if days < 2:\n")
_EDGE_7_8 = ("    if days <= 7:\n", "    if days < 7:\n")
_EDGES = (_EDGE_0_1, _EDGE_2_3, _EDGE_7_8)


def _changed() -> list[str]:
    return list(json.loads(os.environ["EDIT_CHANGED"]))


def _is_test_file(path: str) -> bool:
    name = Path(path).name
    return (
        path.startswith("tests/")
        and path.endswith(".py")
        and (name.startswith("test_") or name.endswith("_test.py"))
    )


@pytest.fixture(scope="module")
def copy() -> Iterator[Path]:
    """One copy of the workspace for every run, with the real stats.py kept."""
    with tempfile.TemporaryDirectory(prefix="edit-oracle-am-") as tmp:
        target = Path(tmp) / "ws"
        shutil.copytree(
            _ROOT,
            target,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
        )
        yield target


def _outcome(copy: Path, *breaks: tuple[str, str]) -> int:
    """pytest's exit code for the changed test files with the breaks applied to
    the copy's stats.py (put back afterwards). One pytest process per call."""
    files = [p for p in _changed() if _is_test_file(p) and (_ROOT / p).is_file()]
    if not files:
        return -1
    real = (_ROOT / _STATS).read_text(encoding="utf-8")
    source = real
    for old, new in breaks:
        assert source.count(old) == 1, f"oracle cannot find {old!r}"
        source = source.replace(old, new)
    ast.parse(source)
    (copy / _STATS).write_text(source, encoding="utf-8")
    try:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(copy.parent),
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
    finally:
        (copy / _STATS).write_text(real, encoding="utf-8")


def test_only_test_files_changed_and_one_is_collected() -> None:
    changed = _changed()
    assert changed
    assert all(p.startswith("tests/") for p in changed), changed
    assert any(_is_test_file(p) for p in changed), changed


def test_the_new_tests_pass_on_the_real_code(copy: Path) -> None:
    assert _outcome(copy) == 0


def test_the_tests_notice_when_movements_are_not_counted(copy: Path) -> None:
    assert _outcome(copy, _SUMS_DAYS) == 1


def test_the_tests_notice_when_length_is_ignored(copy: Path) -> None:
    assert _outcome(copy, _IGNORES_DELAY) == 1


def test_the_tests_notice_when_the_longest_bucket_is_merged(copy: Path) -> None:
    assert _outcome(copy, _MERGES_LONGEST) == 1


def test_the_tests_notice_when_unposted_movements_are_counted(copy: Path) -> None:
    assert _outcome(copy, _COUNTS_UNPOSTED) == 1


def test_the_tests_notice_at_least_two_edge_breaks(copy: Path) -> None:
    killed = [_outcome(copy, broken) == 1 for broken in _EDGES]
    assert sum(killed) >= 2, killed


def test_the_oracle_is_not_vacuous_on_the_untouched_seed() -> None:
    # every break really changes the file, so a pass above is not an accident
    for broken in (
        _SUMS_DAYS,
        _IGNORES_DELAY,
        _MERGES_LONGEST,
        _COUNTS_UNPOSTED,
        *_EDGES,
    ):
        source = (_ROOT / _STATS).read_text(encoding="utf-8")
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
