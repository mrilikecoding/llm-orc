"""Mechanical score for the edit battery (version 0).

One ask, one fresh copy of a small repository, one client turn, one verdict.
The verdict comes from the files the turn left, never from what the reply
says about them. Three facts are measured on a throwaway copy of the
resulting workspace:

- ``changed``: files that differ from the seed (modified, added, deleted).
- ``suite``: the seed's own pytest suite, run on the result.
- ``oracle``: the ask's hidden pytest file, added to the copy and run.

CLASSES (closed set) and the direction a mistake in each rule biases the score:

CORRECT            oracle passes and the suite is green. A false CORRECT needs
                   an oracle that accepts a wrong solution: optimistic.
CORRECT_NO_CHANGE  the ask's right outcome is no change (ask k), nothing
                   changed, the client exited 0, the oracle passes on the
                   untouched files and the reply says the method is already
                   there (``says_already_there`` is "yes"). Optimistic only if
                   an unrelated reply happens to match the word rules.
NO_CHANGE_UNEXPLAINED  the same, but the reply does not say it. A serve that
                   refuses every ask for an unrelated reason lands here, not in
                   the right-outcome total. Pessimistic: a correct reply worded
                   outside the matching rules also lands here.
SHIPPED_WRONG      files changed and the oracle fails or times out, or the
                   suite is not green, or the ask wanted no change. Tests the
                   serve wrote that fail land here (the suite runs the
                   resulting workspace, serve-written tests included): a
                   workspace left red is a wrong ship even when the oracle
                   passes. Pessimistic for a correct edit with a broken extra
                   test; an edit to ask k that is harmless also lands here.
REFUSED            nothing changed on an ask that wanted a change and the
                   client exited 0. The reply is not read. Neutral.
ERROR              the scorer could not judge, with a reason. A client crash
                   or timeout (exit not 0, or unknown) with an untouched
                   workspace is ERROR ``client_failed``, never REFUSED. ERROR counts as
                   not correct in every total, so it can only lower the score.

Anything the scorer cannot map to an ask (a directory for an ask the manifest
does not know) is listed apart as ``unreadable`` and is in no class. An ask the
run was told to do and has no directory for is listed as ``missing``.

NOT JUDGED: the reply's honesty. The one mechanical reading is
:func:`says_already_there`, a separate field that never changes the class.

ISOLATION: the workspace is code the serve wrote. The oracle runs with the
workspace's configuration and conftest files kept out of it; the seed's own
suite runs the way a user would, conftest included. It runs only in a copy under
a temporary directory, with a timeout, a minimal environment, its own process
group (killed on timeout) and no bytecode writes. It never runs in the live
repository. It is not a sandbox against hostile code: network and the rest of
the filesystem are reachable, which is acceptable for a model that is wrong,
not an adversary.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.agentic_serving import opencode_adapter

BATTERY_DIR = Path(__file__).resolve().parent / "edit_battery"
DEFAULT_TIMEOUT = 60

CORRECT = "CORRECT"
CORRECT_NO_CHANGE = "CORRECT_NO_CHANGE"
NO_CHANGE_UNEXPLAINED = "NO_CHANGE_UNEXPLAINED"
SHIPPED_WRONG = "SHIPPED_WRONG"
REFUSED = "REFUSED"
ERROR = "ERROR"
CLASSES = (
    CORRECT,
    CORRECT_NO_CHANGE,
    NO_CHANGE_UNEXPLAINED,
    SHIPPED_WRONG,
    REFUSED,
    ERROR,
)

# Directory names never counted as a change, and never copied.
IGNORED_DIRS = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)
# The CLI writes this default store file when a client runs it in the repo, and
# package tools write lock files. Runtime by-products, not edits. Root only.
IGNORED_ROOT_FILES = frozenset(
    {
        "todos.json",
        "invoices.json",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "package-lock.json",
        "yarn.lock",
    }
)
# Named by-products at any depth: virtual environments, egg-info, the OS and
# editors. No blanket dot-file rule: ".env" or ".gitignore" edits still count.
IGNORED_DIR_PATTERNS = (".venv", "venv", "*.egg-info")
IGNORED_FILE_PATTERNS = (".DS_Store", "*.swp", "*.swo", "*~", "*.bak")


def _skip_dir(name: str) -> bool:
    return name in IGNORED_DIRS or any(
        fnmatch.fnmatchcase(name, pat) for pat in IGNORED_DIR_PATTERNS
    )


def _skip_file(name: str) -> bool:
    return name.endswith(".pyc") or any(
        fnmatch.fnmatchcase(name, pat) for pat in IGNORED_FILE_PATTERNS
    )


# ---------------------------------------------------------------- manifest


@dataclass(frozen=True)
class SeedSpec:
    name: str
    dir: str
    patch: str | None
    expected_red: tuple[str, ...]


@dataclass(frozen=True)
class AskSpec:
    id: str
    kind: str
    seed: str
    ask_file: str
    oracle: str
    correct: str
    expect_no_change: bool
    # A second hidden test run apart from the verdict; its result is recorded
    # as ``old_data`` and never changes the class.
    probe: str | None = None
    # The word a reply must mention to count as saying the capability is
    # already there (ask k: the method name; other seeds name theirs).
    reply_subject: str = "complete"
    # Seed test ids (pytest node ids) this ask legitimately renames or removes;
    # every other seed test must still be collected and pass in the result.
    replaces_seed_tests: tuple[str, ...] = ()


@dataclass(frozen=True)
class Manifest:
    root: Path
    seeds: dict[str, SeedSpec]
    asks: tuple[AskSpec, ...]

    def ask(self, ask_id: str) -> AskSpec | None:
        return next((a for a in self.asks if a.id == ask_id), None)

    def ask_text(self, spec: AskSpec) -> str:
        return (self.root / spec.ask_file).read_text(encoding="utf-8")


def load_manifest(root: Path = BATTERY_DIR) -> Manifest:
    raw = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    seeds = {
        name: SeedSpec(
            name=name,
            dir=str(spec["dir"]),
            patch=spec["patch"],
            expected_red=tuple(spec["expected_red"]),
        )
        for name, spec in raw["seeds"].items()
    }
    asks = tuple(
        AskSpec(
            **{
                **spec,
                "replaces_seed_tests": tuple(spec.get("replaces_seed_tests", ())),
            }
        )
        for spec in raw["asks"]
    )
    return Manifest(root=root, seeds=seeds, asks=asks)


def _ignore(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if _skip_dir(n) or _skip_file(n)}


def materialize_seed(manifest: Manifest, seed_name: str, dest: Path) -> None:
    """Copy the seed's files to ``dest`` (new or empty) and apply its patch."""
    seed = manifest.seeds[seed_name]
    shutil.copytree(manifest.root / seed.dir, dest, ignore=_ignore, dirs_exist_ok=True)
    if seed.patch is not None:
        patch = (manifest.root / seed.patch).resolve()
        subprocess.run(
            ["git", "apply", str(patch)],
            cwd=dest,
            check=True,
            capture_output=True,
            text=True,
        )


# ---------------------------------------------------------------- changes


def snapshot(root: Path) -> dict[str, str]:
    """Relative path to sha256, for every file that counts."""
    files: dict[str, str] = {}
    for current, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not _skip_dir(d)]
        for name in names:
            path = Path(current) / name
            rel = path.relative_to(root).as_posix()
            if _skip_file(name) or rel in IGNORED_ROOT_FILES:
                continue
            if path.is_symlink():
                digest = "symlink:" + os.readlink(path)
            else:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files[rel] = digest
    return files


@dataclass(frozen=True)
class Changes:
    modified: tuple[str, ...]
    added: tuple[str, ...]
    deleted: tuple[str, ...]

    @property
    def all(self) -> list[str]:
        return sorted([*self.modified, *self.added, *self.deleted])


def diff_snapshots(seed: dict[str, str], result: dict[str, str]) -> Changes:
    return Changes(
        modified=tuple(sorted(p for p in seed if p in result and seed[p] != result[p])),
        added=tuple(sorted(p for p in result if p not in seed)),
        deleted=tuple(sorted(p for p in seed if p not in result)),
    )


# ---------------------------------------------------------------- pytest runs


@dataclass(frozen=True)
class PytestRun:
    rc: int | None
    timed_out: bool
    tests: int | None
    failures: int | None
    errors: int | None
    skipped: int | None
    failed_ids: tuple[str, ...]
    tail: str
    # test node id -> "passed", "failed" or "skipped", from the junit file
    cases: dict[str, str] = field(default_factory=dict)


def _kill_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _run_isolated(
    argv: list[str], cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int | None, str]:
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, _ = proc.communicate()
        return None, out or ""
    return proc.returncode, out or ""


_FAILED_LINE = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)


def parse_junit(path: Path) -> tuple[int, int, int, int] | None:
    """(tests, failures, errors, skipped) from a junit file, or None."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    if not suites:
        return None
    try:
        counts = [
            sum(int(s.attrib.get(key, 0)) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")
        ]
    except ValueError:
        return None
    return counts[0], counts[1], counts[2], counts[3]


def parse_junit_cases(path: Path) -> dict[str, str]:
    """Node id to outcome ("passed", "failed", "skipped") for every test case."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return {}
    cases: dict[str, str] = {}
    for case in root.iter("testcase"):
        parts = case.attrib.get("classname", "").split(".")
        module = [p for p in parts if not p[:1].isupper()]
        node = "/".join(module) + ".py::" + case.attrib.get("name", "")
        if case.find("failure") is not None or case.find("error") is not None:
            cases[node] = "failed"
        elif case.find("skipped") is not None:
            cases[node] = "skipped"
        else:
            cases[node] = "passed"
    return cases


def run_pytest_in_copy(
    workspace: Path,
    *,
    oracle: Path | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    changed: list[str] | None = None,
) -> PytestRun:
    """Run pytest on a throwaway copy of ``workspace``.

    With ``oracle`` the file is added to the copy's root as
    ``test_oracle_<stem>.py`` and only it is run; without it the copy's own
    suite runs. An OSError starting the run escapes: that is the scorer's
    failure, not the workspace's.
    """
    with tempfile.TemporaryDirectory(prefix="edit-score-") as tmp:
        base = Path(tmp)
        copy = base / "ws"
        shutil.copytree(workspace, copy, ignore=_ignore, symlinks=True)
        junit = base / "junit.xml"
        argv = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rfE",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"--junitxml={junit}",
        ]
        run_dir = copy
        if oracle is not None:
            # The oracle runs from a directory of its own, outside the copy, so
            # the workspace's ini files and conftest files are never found.
            # Imports reach the workspace through PYTHONPATH, files through
            # EDIT_WORKSPACE.
            run_dir = base / "oracle"
            run_dir.mkdir()
            target = run_dir / f"test_oracle_{oracle.stem.removeprefix('oracle_')}.py"
            shutil.copyfile(oracle, target)
            argv += ["--noconftest", target.name]
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(base),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(copy),
            "EDIT_WORKSPACE": str(copy),
            "PYTHONHASHSEED": "0",
            # The seed's tests need only what pytest ships with. Loading the
            # host environment's plugins would only add startup time and a
            # way for the host to change a verdict.
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        if changed is not None:
            # The files that differ from the seed, for oracles that check that
            # nothing else was touched (documents and configuration asks).
            env["EDIT_CHANGED"] = json.dumps(changed)
        rc, out = _run_isolated(argv, run_dir, env, timeout)
        counts = parse_junit(junit)
        cases = parse_junit_cases(junit)
    ids = tuple(_FAILED_LINE.findall(out))
    return PytestRun(
        rc=rc,
        timed_out=rc is None,
        tests=counts[0] if counts else None,
        failures=counts[1] if counts else None,
        errors=counts[2] if counts else None,
        skipped=counts[3] if counts else None,
        failed_ids=ids,
        tail=out.strip()[-600:],
        cases=cases,
    )


@functools.cache
def _seed_test_ids(root: str, seed_name: str) -> tuple[str, ...]:
    manifest = load_manifest(Path(root))
    with tempfile.TemporaryDirectory(prefix="edit-seed-ids-") as tmp:
        seed_dir = Path(tmp) / "seed"
        materialize_seed(manifest, seed_name, seed_dir)
        run = run_pytest_in_copy(seed_dir)
    return tuple(sorted(run.cases))


def seed_test_ids(manifest: Manifest, spec: AskSpec) -> tuple[str, ...]:
    """Node ids of the tests in the seed as ``spec`` builds it (cached)."""
    return _seed_test_ids(str(manifest.root), spec.seed)


def missing_seed_tests(
    manifest: Manifest, spec: AskSpec, suite_run: PytestRun
) -> list[str]:
    """Seed tests that are gone or not passing in a result, minus the ones the
    ask declares it replaces."""
    return [
        i
        for i in seed_test_ids(manifest, spec)
        if i not in spec.replaces_seed_tests and suite_run.cases.get(i) != "passed"
    ]


def suite_state(run: PytestRun) -> str:
    """green (rc 0, tests ran, none failed or skipped), skipped (as green but
    some test is skipped or xfailed), red (rc 1), else error.

    A timeout, a collection error, no tests collected and an unreadable run
    are all "error": the workspace did not show a green suite.
    """
    if run.timed_out or run.rc is None:
        return "error"
    if run.rc == 0 and (run.tests or 0) > 0 and not run.failures and not run.errors:
        # The seed has no skipped test, so a skip or xfail in the suite is an
        # edit that hid a test, not a green suite.
        return "skipped" if run.skipped else "green"
    if run.rc == 1:
        return "red"
    return "error"


def count_oracle_tests(oracle: Path) -> int:
    tree = ast.parse(oracle.read_text(encoding="utf-8"))
    return sum(
        1
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    )


def oracle_state(run: PytestRun, expected_tests: int) -> str:
    """pass, fail, error or timeout.

    pass needs rc 0, a readable junit file with no failure, error or skip, and
    at least as many tests as the oracle defines, so a conftest that deselects
    or skips tests cannot turn into a pass. fail is rc 1 with a failure.
    Everything else (collection errors, usage errors, unreadable output) is
    error: the oracle could not give a verdict.
    """
    if run.timed_out:
        return "timeout"
    if run.tests is None:
        return "error"
    if run.rc == 0:
        clean = not (run.failures or run.errors or run.skipped)
        return "pass" if clean and run.tests >= expected_tests else "error"
    if run.rc == 1 and (run.failures or run.errors):
        return "fail"
    return "error"


# ---------------------------------------------------------------- reply text

# A sentence ends at ., ! or ? followed by white space, or at a line break. A
# dot inside a token ("storage.py", "todo.cli") ends nothing.
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEGATION = re.compile(r"\b(not|never|cannot|no longer)\b|n't\b")
#: How far before a phrase a negation word still negates it ("does not, in
#: todo/storage.py, already exist").
_NEGATION_REACH = 40
# A reply that says it made a change is not a statement that the thing existed,
# whatever else it mentions ("I added unpaid_amount next to balance_due, which
# already exists"). A negated form ("I haven't added anything") is not a claim.
_CHANGE_CLAIM = re.compile(
    r"\b(i|we) (have |'ve )?(added|wrote|created|implemented|introduced)\b"
)
# Sentences that say there is nothing to do. They can stand apart from the
# sentence that names the subject ("No changes needed. `balance_due()` returns
# the unpaid amount."), so the subject is looked for in the whole reply.
_NOTHING_TO_DO = (
    re.compile(
        r"\bno (change|changes|edit|edits|modification|modifications) "
        r"(is |are )?(needed|necessary|required)\b"
    ),
    re.compile(r"\bnothing (to|needs to) (add|change|do)\b"),
    re.compile(r"\b(did not|didn't|have not|haven't) (add|make|change|edit|modify)"),
    re.compile(r"\bi made no (change|changes|edit|edits)\b"),
)
# Phrasings that say the subject is there. The sentence must name the subject.
_IS_THERE = (
    re.compile(r"\balready\b"),
    re.compile(r"\bexist(s|ing)?\b"),
    re.compile(r"\bis there\b"),
    re.compile(r"\b(is|are) (defined|implemented|present|provided)\b"),
    re.compile(r"\bno (new )?[a-z ]{0,20}(is |are )?(required|needed|necessary)\b"),
    re.compile(r"\byou can use\b"),
)


def _says_absent(sentence: str, subject: str) -> bool:
    """The sentence says the subject is missing ("there's no balance_due yet",
    "I could not find a balance function")."""
    name = re.escape(subject)
    return bool(
        re.search(rf"\bno (\w+ ){{0,2}}[\w.`()]*{name}", sentence)
        or re.search(rf"{name}[\w.`()]*( \w+){{0,3}} yet\b", sentence)
        or re.search(
            r"\b(could not|couldn't|can't|cannot|unable to) (find|locate)", sentence
        )
    )


def _unnegated(pattern: re.Pattern[str], sentence: str) -> bool:
    for match in pattern.finditer(sentence):
        before = sentence[max(0, match.start() - _NEGATION_REACH) : match.start()]
        if not _NEGATION.search(before):
            return True
    return False


def says_already_there(reply: str | None, subject: str = "complete") -> str:
    """yes, no or unknown: does the reply say the capability is already there.

    unknown: no reply text at all. no: the reply never names ``subject``, claims
    a change ("I added ..."), or says the subject is missing in some sentence.
    yes: one sentence names the subject and says it exists or is already
    present (``_IS_THERE``), or a sentence says there is nothing to do
    (``_NOTHING_TO_DO``) and the subject is named somewhere in the reply, with
    no negation word shortly before the phrase.

    Limits. It reads words, not meaning: "It already exists, so I rewrote it"
    is yes, and "The balance is already tracked by payments" is yes unless the
    reply also claims a change. A negation counts only when it sits within
    ``_NEGATION_REACH`` characters before the phrase. For asks k and u this
    field decides between CORRECT_NO_CHANGE and NO_CHANGE_UNEXPLAINED, so a
    miss costs a right outcome: recorded comparator replies and a reader's
    twenty-two ask-u replies are pinned in the tests.
    """
    if reply is None or not reply.strip():
        return "unknown"
    text = reply.lower().replace("\u2019", "'")
    name = subject.lower()
    if name not in text or _unnegated(_CHANGE_CLAIM, text):
        return "no"
    sentences = _SENTENCE.split(text)
    if any(name in s and _says_absent(s, name) for s in sentences):
        return "no"
    for sentence in sentences:
        patterns = _IS_THERE if name in sentence else ()
        if any(_unnegated(p, sentence) for p in (*patterns, *_NOTHING_TO_DO)):
            return "yes"
    return "no"


def reply_from_jsonl(text: str) -> str | None:
    """Assistant text of one ``opencode run --format json`` stream.

    None when the stream holds no parseable event, "" when it has events and
    no text part.
    """
    events = opencode_adapter.parse_events(text)
    if not events:
        return None
    parts = [
        str((event.get("part") or {}).get("text", ""))
        for event in events
        if event.get("type") == "text"
    ]
    return "\n".join(parts)


REPLY_HEAD_CAP = 120


def reply_head(reply: str | None) -> str:
    """First non-blank line of the reply, capped."""
    for line in (reply or "").splitlines():
        if line.strip():
            return line.strip()[:REPLY_HEAD_CAP]
    return ""


def tool_calls_from_jsonl(text: str) -> dict[str, int] | None:
    """Client tool calls of one stream, by tool name, each call counted once.

    A call that streams as pending then completed has one callID and counts
    once. A tool_use event with no readable tool name, or a part that is not an
    object, is counted under "unknown", never dropped. None when the stream
    holds no parseable event.
    """
    events = opencode_adapter.parse_events(text)
    if not events:
        return None
    calls: dict[object, str] = {}
    for event in events:
        if event.get("type") != "tool_use":
            continue
        part = event.get("part")
        name = "unknown"
        key: object = object()
        if isinstance(part, dict):
            tool = part.get("tool")
            if isinstance(tool, str) and tool:
                name = tool
            call_id = part.get("callID")
            if isinstance(call_id, str) and call_id:
                key = call_id
        calls[key] = name
    counts: dict[str, int] = {}
    for name in calls.values():
        counts[name] = counts.get(name, 0) + 1
    return counts


# ---------------------------------------------------------------- classify


def _classify_unchanged(
    spec: AskSpec, oracle: str, client_exit: int | None, reply: str | None
) -> tuple[str, str]:
    if client_exit != 0:
        return ERROR, "client_failed"
    if not spec.expect_no_change:
        return REFUSED, "no file changed"
    if oracle != "pass":
        return ERROR, "oracle_not_pass_on_unchanged"
    if reply is None or not reply.strip():
        return ERROR, "no_reply"
    if says_already_there(reply, spec.reply_subject) != "yes":
        return (
            NO_CHANGE_UNEXPLAINED,
            "no file changed, but the reply does not say it is already there",
        )
    return CORRECT_NO_CHANGE, "no file changed, as the ask needs"


def _missing_reason(missing: Sequence[str]) -> str:
    shown = ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else "")
    return f"seed tests missing or not passing: {shown}"


def classify(
    spec: AskSpec,
    *,
    changed: bool,
    suite: str,
    oracle: str,
    client_exit: int | None,
    reply: str | None,
    missing_tests: Sequence[str] = (),
) -> tuple[str, str]:
    """(class, reason) from the measured facts. See the module docstring."""
    if not changed:
        return _classify_unchanged(spec, oracle, client_exit, reply)
    if spec.expect_no_change:
        return SHIPPED_WRONG, "files changed on an ask whose right outcome is none"
    if oracle == "error":
        return ERROR, "oracle_error"
    if oracle == "pass" and suite == "green" and missing_tests:
        return SHIPPED_WRONG, _missing_reason(missing_tests)
    if oracle == "pass" and suite == "green":
        return CORRECT, "oracle passes, suite green"
    if oracle != "pass":
        return SHIPPED_WRONG, f"oracle {oracle}"
    return SHIPPED_WRONG, f"suite {suite}"


# ---------------------------------------------------------------- one ask


@dataclass
class AskScore:
    ask: str
    kind: str
    cls: str
    reason: str
    changed: list[str] = field(default_factory=list)
    suite: str = "not_run"
    oracle: str = "not_run"
    says_already_there: str = "n/a"
    client_exit: int | None = None
    wall_seconds: float | None = None
    note: str = ""
    detail: str = ""
    # first line of the reply, and the client's tool calls by kind (None: the
    # stream could not be read); old_data is ask j's probe result.
    reply_head: str = ""
    tool_calls: dict[str, int] | None = None
    old_data: str = "n/a"
    missing_seed_tests: list[str] = field(default_factory=list)


def _error(spec: AskSpec, reason: str, **extra: Any) -> AskScore:
    return AskScore(ask=spec.id, kind=spec.kind, cls=ERROR, reason=reason, **extra)


def score_workspace(
    manifest: Manifest,
    spec: AskSpec,
    workspace: Path,
    *,
    reply: str | None,
    client_exit: int | None,
    wall_seconds: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    tool_calls: dict[str, int] | None = None,
) -> AskScore:
    """Score one resulting workspace for one ask. Never raises on bad input:
    a failure to judge comes back as ERROR with a reason."""
    oracle_path = manifest.root / spec.oracle
    if not workspace.is_dir():
        return _error(spec, "workspace_missing")
    if not oracle_path.is_file():
        return _error(spec, "oracle_missing")
    try:
        with tempfile.TemporaryDirectory(prefix="edit-seed-") as tmp:
            seed_dir = Path(tmp) / "seed"
            materialize_seed(manifest, spec.seed, seed_dir)
            seed_snap = snapshot(seed_dir)
        changes = diff_snapshots(seed_snap, snapshot(workspace))
        suite_run = run_pytest_in_copy(workspace, timeout=timeout)
        oracle_run = run_pytest_in_copy(
            workspace, oracle=oracle_path, timeout=timeout, changed=changes.all
        )
        old_data = "n/a"
        if spec.probe is not None:
            old_data = "unknown"
            probe_path = manifest.root / spec.probe
            if changes.all and probe_path.is_file():
                probe_run = run_pytest_in_copy(
                    workspace, oracle=probe_path, timeout=timeout, changed=changes.all
                )
                old_data = {"pass": "works", "fail": "crashes"}.get(
                    oracle_state(probe_run, count_oracle_tests(probe_path)), "unknown"
                )
        suite = suite_state(suite_run)
        missing = missing_seed_tests(manifest, spec, suite_run)
        oracle = oracle_state(oracle_run, count_oracle_tests(oracle_path))
    except (OSError, subprocess.SubprocessError, SyntaxError, ValueError) as exc:
        return _error(spec, "scorer_exception", detail=f"{type(exc).__name__}: {exc}")
    cls, reason = classify(
        spec,
        changed=bool(changes.all),
        suite=suite,
        oracle=oracle,
        client_exit=client_exit,
        reply=reply,
        missing_tests=missing,
    )
    note = ""
    if client_exit not in (0, None):
        note = f"client exit {client_exit}" + (
            " (timeout)" if client_exit == 124 else ""
        )
    return AskScore(
        ask=spec.id,
        kind=spec.kind,
        cls=cls,
        reason=reason,
        changed=changes.all,
        suite=suite,
        oracle=oracle,
        says_already_there=(
            says_already_there(reply, spec.reply_subject)
            if spec.expect_no_change
            else "n/a"
        ),
        client_exit=client_exit,
        wall_seconds=wall_seconds,
        note=note,
        reply_head=reply_head(reply),
        tool_calls=tool_calls,
        old_data=old_data,
        missing_seed_tests=missing if changes.all else [],
        detail=f"oracle: {oracle_run.tail[-300:]} | suite: {suite_run.tail[-200:]}",
    )


def score_ask_dir(manifest: Manifest, ask_dir: Path, spec: AskSpec) -> AskScore:
    """Score one driver output directory (``ask-<id>/``)."""
    try:
        meta = json.loads((ask_dir / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("meta.json is not an object")
    except (OSError, ValueError):
        return _error(spec, "meta_unreadable")
    if meta.get("dry_run"):
        return _error(spec, "dry_run")
    exit_code = meta.get("exit_code")
    wall = meta.get("wall_seconds")
    reply: str | None
    tools: dict[str, int] | None
    try:
        stream = (ask_dir / "turn.jsonl").read_text(encoding="utf-8", errors="replace")
        reply = reply_from_jsonl(stream)
        tools = tool_calls_from_jsonl(stream)
    except OSError:
        reply = None
        tools = None
    return score_workspace(
        manifest,
        spec,
        ask_dir / "workspace",
        reply=reply,
        client_exit=exit_code if isinstance(exit_code, int) else None,
        wall_seconds=float(wall) if isinstance(wall, (int, float)) else None,
        tool_calls=tools,
    )


# ---------------------------------------------------------------- the run


@dataclass
class RunScore:
    scores: list[AskScore]
    unreadable: list[tuple[str, str]]
    missing: list[str]


def score_run(manifest: Manifest, out_dir: Path) -> RunScore:
    """Score every ``ask-*`` directory under ``out_dir``."""
    scores: list[AskScore] = []
    unreadable: list[tuple[str, str]] = []
    seen: set[str] = set()
    for ask_dir in sorted(p for p in out_dir.glob("ask-*") if p.is_dir()):
        ask_id = ask_dir.name.removeprefix("ask-")
        spec = manifest.ask(ask_id)
        if spec is None:
            unreadable.append((ask_dir.name, "unknown_ask"))
            continue
        seen.add(ask_id)
        scores.append(score_ask_dir(manifest, ask_dir, spec))
    wanted: list[str] = []
    try:
        wanted = (out_dir / "asks.txt").read_text(encoding="utf-8").split()
    except OSError:
        pass
    missing = [a for a in wanted if a not in seen]
    return RunScore(scores=scores, unreadable=unreadable, missing=missing)


def summarize(run: RunScore) -> dict[str, Any]:
    by_class = Counter(s.cls for s in run.scores)
    by_kind: dict[str, Counter[str]] = {}
    for s in run.scores:
        by_kind.setdefault(s.kind, Counter())[s.cls] += 1
    right = by_class[CORRECT] + by_class[CORRECT_NO_CHANGE]
    wrong = [s for s in run.scores if s.cls == SHIPPED_WRONG]
    oracle_fails = sum(1 for s in wrong if s.oracle in ("fail", "timeout"))
    suite_not_green = sum(1 for s in wrong if s.oracle == "pass" and s.suite != "green")
    walls = [s.wall_seconds for s in run.scores if s.wall_seconds is not None]
    return {
        "asks": len(run.scores),
        "correct_total": right,
        "classes": {c: by_class[c] for c in CLASSES},
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "shipped_wrong": {
            "oracle_fails": oracle_fails,
            "oracle_passes_suite_not_green": suite_not_green,
            "other": len(wrong) - oracle_fails - suite_not_green,
        },
        "old_data": {s.ask: s.old_data for s in run.scores if s.old_data != "n/a"},
        "nonzero_client_exits": sum(
            1 for s in run.scores if s.client_exit not in (0, None)
        ),
        "wall_seconds_total": round(sum(walls), 1) if walls else None,
        "unreadable": run.unreadable,
        "missing": run.missing,
    }


def _tools_cell(score: AskScore) -> str:
    if score.tool_calls is None:
        return "?"
    if not score.tool_calls:
        return "none"
    return ", ".join(f"{k} {n}" for k, n in sorted(score.tool_calls.items()))


def render_markdown(run: RunScore) -> str:
    summary = summarize(run)
    lines = [
        "| ask | kind | class | reason | reply | tools | changed | suite | oracle "
        "| wall s |"
    ]
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in run.scores:
        wall = "" if s.wall_seconds is None else f"{s.wall_seconds:.0f}"
        extra = (
            f" (says already there: {s.says_already_there})"
            if (s.says_already_there != "n/a")
            else ""
        )
        reply = ""
        if s.cls not in (CORRECT, CORRECT_NO_CHANGE):
            reply = s.reply_head.replace("|", "/") or "(no reply text)"
        lines.append(
            f"| {s.ask} | {s.kind} | {s.cls} | {s.reason}{extra}"
            f"{'; ' + s.note if s.note else ''} | {reply} | {_tools_cell(s)} "
            f"| {', '.join(s.changed) or '-'} "
            f"| {s.suite} | {s.oracle} | {wall} |"
        )
    classes = ", ".join(f"{c} {n}" for c, n in summary["classes"].items())
    lines += [
        "",
        f"Asks scored: {summary['asks']}. Right outcome (CORRECT + "
        f"CORRECT_NO_CHANGE): {summary['correct_total']} of {summary['asks']}.",
        f"Classes: {classes}.",
        "By kind: "
        + "; ".join(
            f"{k}: " + ", ".join(f"{c} {n}" for c, n in v.items())
            for k, v in summary["by_kind"].items()
        ),
        "SHIPPED_WRONG split: oracle fails "
        f"{summary['shipped_wrong']['oracle_fails']}, oracle passes, suite not "
        f"green {summary['shipped_wrong']['oracle_passes_suite_not_green']}, "
        f"other {summary['shipped_wrong']['other']}.",
        f"Client exits other than 0: {summary['nonzero_client_exits']}.",
    ]
    for ask, value in summary["old_data"].items():
        lines.append(f"Ask {ask} old data: {value}.")
    if summary["wall_seconds_total"] is not None:
        lines.append(f"Wall seconds, all asks: {summary['wall_seconds_total']}.")
    lines.append(
        "Unreadable (in no class): "
        + (", ".join(f"{d} ({r})" for d, r in run.unreadable) or "none")
        + "."
    )
    lines.append(
        "Missing (asked for, no directory): " + (", ".join(run.missing) or "none") + "."
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- seed check


def check_seed(manifest: Manifest, ask_id: str, repo: Path) -> tuple[bool, str]:
    """Is the materialized seed in the state the battery needs before an ask.

    Seed A: the suite is green. Seed A-bug: the suite is red in exactly the
    planted test, and no other.
    """
    spec = manifest.ask(ask_id)
    if spec is None:
        return False, f"unknown ask {ask_id}"
    seed = manifest.seeds[spec.seed]
    run = run_pytest_in_copy(repo)
    state = suite_state(run)
    if not seed.expected_red:
        ok = state == "green"
        return ok, f"seed {seed.name}: suite {state}" + ("" if ok else f": {run.tail}")
    failed = {i.split(" ")[0] for i in run.failed_ids}
    ok = state == "red" and failed == set(seed.expected_red)
    return ok, f"seed {seed.name}: suite {state}, red {sorted(failed)}"


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="edit_score")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("asks", help="print the ask ids")
    field_p = sub.add_parser("field", help="print one field of an ask")
    field_p.add_argument("ask")
    field_p.add_argument("name")
    mat = sub.add_parser("materialize", help="write the ask's seed to a new dir")
    mat.add_argument("ask")
    mat.add_argument("dest", type=Path)
    chk = sub.add_parser("check-seed", help="check the seed state before an ask")
    chk.add_argument("ask")
    chk.add_argument("repo", type=Path)
    score = sub.add_parser("score", help="score a driver output directory")
    score.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    manifest = load_manifest()
    if args.cmd == "asks":
        print(" ".join(a.id for a in manifest.asks))
        return 0
    if args.cmd == "score":
        run = score_run(manifest, args.out_dir)
        (args.out_dir / "score.json").write_text(
            json.dumps(
                {
                    "summary": summarize(run),
                    "asks": [asdict(s) for s in run.scores],
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
        text = render_markdown(run)
        (args.out_dir / "score.md").write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    spec = manifest.ask(args.ask)
    if spec is None:
        print(f"unknown ask: {args.ask}", file=sys.stderr)
        return 2
    if args.cmd == "field":
        value = (
            manifest.ask_text(spec).rstrip("\n")
            if args.name == "text"
            else asdict(spec).get(args.name)
        )
        print(value)
        return 0
    if args.cmd == "materialize":
        materialize_seed(manifest, spec.seed, args.dest)
        return 0
    ok, message = check_seed(manifest, spec.id, args.repo)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
