"""Outcomes table: one row per recorded build round of the serve.

The serve records every build round of every live run in a request's
`execution.json` (`loop_iterations`). This module turns those records into
one JSON line per round, so rates can be read from the records instead of
guessed. The rule it serves: before a gate, retry or routing change is
built, read two numbers from the records, how often the situation occurs
and how often the change would flip the outcome when it does.

Rows carry workspace content (ask text, file names), so the JSONL is
written outside the repository by default and never committed.

Every rule that classifies a row says what it does with input it does not
recognize, and that is never a silent default into a real category:

SHAPE   route target build-gated-round -> tests-first
        build-code-first-round -> code-first
        build-code-round -> held-code-only
        no route node (the test writer and friends run directly) -> tests-only
        any other route target, or none -> `unknown:<target>`
        edit-shapes records: the arm name (baseline is the tests-first
        ensemble)

ASK KIND, the first rule that fires
        no route -> tests-only
        gather.existing_tests non-empty -> fix-led-existing
        gather.prior_status new / known / unknown -> new-file / edit-known /
        edit-unknown
        prior_status present but anything else -> other
        prior_status absent (older records): prior_surface non-empty ->
        edit-known, else new-file; `kind_source` starts with `inferred:`

REASON CLASS from accept_gate.reason, accepted rounds are `accepted`; a
        reason no rule matches is `other`

ACCEPTED is accept_gate.accept and must be a real boolean. A round whose
        accept is anything else is skipped and counted.

Records that cannot become rows are skipped, counted per reason and named
(first few paths, relative to the runs directory). Nothing is dropped
without a count. The same request reached twice (a `latest` symlink, a
copy) counts once, and a request whose rounds sit in two files is refused
whole, because its round numbers and final outcome cannot be trusted.

Usage:
    python -m benchmarks.agentic_serving.outcomes extract RUNS_DIR [--out PATH]
        [--run GLOB ...]
    python -m benchmarks.agentic_serving.outcomes tables ROWS.jsonl
        [--exclude-inferred]
    python -m benchmarks.agentic_serving.outcomes rates ROWS.jsonl
        [--shape S] [--ask-kind K] [--round N] [--reason-class C]
        [--target-file F] [--ask-contains TEXT] [--traffic T]
        [--source live|edit-shapes|all]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.agentic_serving.outcomes_report import (
    Filters,
    format_rates,
    format_tables,
)

Row = dict[str, Any]

DEFAULT_OUT = Path(tempfile.gettempdir()) / "outcomes" / "rounds.jsonl"
LADDER_TURNS = 13
MAX_EXAMPLES = 5

SHAPE_OF_TARGET = {
    "build-gated-round": "tests-first",
    "build-code-first-round": "code-first",
    "build-code-round": "held-code-only",
}
RETRY_MARK = "\n\n[Previous round rejected"

SKIP_UNREADABLE = "execution.json unreadable or not a JSON object"
SKIP_NO_ROUNDS = "request without loop iterations, deliverable not recognized"
SKIP_CLIENT_CALL = (
    "request without loop iterations that handed a call to the client "
    "(finish false) or was suspended"
)
SKIP_FINAL_ANSWER = "request without loop iterations that gave a final answer"
SKIP_DUPLICATE = "same request reached twice (symlink or copy), read once"
SKIP_SPLIT_TURN = "request recorded in more than one file, refused whole"
SKIP_ITERATION_ORDER = "iteration numbers not 1..n in order, request refused"
SKIP_OUTSIDE_SERVING = "execution.json outside state/artifacts/serving"
SKIP_NO_GATHER = "round without a readable gather node"
SKIP_NO_ACCEPT_GATE = "round without a readable accept_gate node"
SKIP_NO_BOOLEAN_ACCEPT = "round whose accept_gate.accept is not a boolean"
SKIP_EDIT_UNREADABLE = "edit-shapes record unreadable"
SKIP_EDIT_NO_GATHER = "edit-shapes record without gather or accept_gate"
NOTE_LADDER_NO_RECORDS = "ladder in a run with no round records (not counted)"
NOTE_NO_SCORE_ROW = "edit-shapes record without an oracle score row (kept)"

_SERVING = re.compile(r"(^|/)state/artifacts/serving/[^/]+/execution\.json$")


@dataclass
class Extraction:
    rows: list[Row] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[str]] = field(default_factory=dict)
    notes: Counter[str] = field(default_factory=Counter)
    ladders: list[str] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)

    def skip(self, reason: str, where: str) -> None:
        self.skipped[reason] += 1
        names = self.examples.setdefault(reason, [])
        if len(names) < MAX_EXAMPLES:
            names.append(where)


def _json_node(node: Any) -> dict[str, Any] | None:
    if not isinstance(node, dict):
        return None
    try:
        value = json.loads(node["response"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def split_ask(gather: dict[str, Any]) -> str:
    ask = gather.get("ask") or gather.get("requirement") or ""
    ask = ask.split(RETRY_MARK)[0]
    return str(ask).strip().split("\n")[0][:200]


def classify_reason(accept: bool, reason: str) -> str:
    if accept:
        return "accepted"
    text = reason.lower()
    if "no longer defines" in text:
        return "dropped-definitions"
    if "exactly as it was" in text:
        return "no-change"
    if "as it was before this change" in text:
        return "tests-pass-on-prior"
    if "never exercise" in text:
        return "tests-never-exercise"
    if "did not pass" in text and "inadequate" in text:
        return "failed-and-inadequate"
    if "did not pass" in text:
        return "tests-failed"
    if "inadequate" in text:
        return "tests-inadequate"
    return "other"


def ask_kind(routed: bool, gather: dict[str, Any]) -> tuple[str, str]:
    if not routed:
        return "tests-only", "route"
    if gather.get("existing_tests"):
        return "fix-led-existing", "existing_tests"
    if "prior_status" in gather:
        status = gather["prior_status"]
        kinds = {"new": "new-file", "known": "edit-known", "unknown": "edit-unknown"}
        if status in kinds:
            return kinds[status], "prior_status"
        return "other", f"unrecognized:prior_status={status}"
    if gather.get("prior_surface"):
        return "edit-known", "inferred:prior_surface"
    return "new-file", "inferred:no_prior_surface"


def _round_row(nodes: dict[str, Any], shape: str, routed: bool) -> Row | str:
    """The row for one round's nodes, or the skip reason."""
    gather = _json_node(nodes.get("gather"))
    if gather is None:
        return SKIP_NO_GATHER
    gate = _json_node(nodes.get("accept_gate"))
    if gate is None:
        return SKIP_NO_ACCEPT_GATE
    accept = gate.get("accept")
    if not isinstance(accept, bool):
        return SKIP_NO_BOOLEAN_ACCEPT
    executor = _json_node(nodes.get("executor")) or {}
    kind, kind_source = ask_kind(routed, gather)
    reason = str(gate.get("reason", ""))
    return {
        "shape": shape,
        "ask": split_ask(gather),
        "ask_kind": kind,
        "kind_source": kind_source,
        "target_file": gather.get("target_file") or "",
        "tests_pass": executor.get("tests_pass"),
        "n_tests": executor.get("n_tests"),
        "participation_kind": executor.get("participation_kind"),
        "accept": accept,
        "reason": reason,
        "reason_class": classify_reason(accept, reason),
        "retry_note": RETRY_MARK in (gather.get("requirement") or ""),
        "has_probe": "probe" in nodes,
        "has_whole_file": "whole_file" in nodes,
    }


def _shape_and_nodes(results: dict[str, Any]) -> tuple[str, dict[str, Any], bool]:
    if "route" not in results:
        return "tests-only", results, False
    target = (_json_node(results["route"]) or {}).get("target", "")
    shape = SHAPE_OF_TARGET.get(target, f"unknown:{target}")
    dispatch = results.get("dispatch")
    nodes = dispatch.get("results", {}) if isinstance(dispatch, dict) else {}
    return shape, nodes, True


def read_tsv(path: Path) -> dict[str, str]:
    seats: dict[str, str] = {}
    if not path.exists():
        return seats
    for line in path.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 3:
            seats[parts[0].replace("agentic-", "")] = parts[2]
    return seats


def _first_commit(path: Path) -> str | None:
    if not path.exists():
        return None
    match = re.search(r"commit\s+([0-9a-f]{7,40})", path.read_text())
    return match.group(1)[:8] if match else None


_REQUEST_TIME = re.compile(r"(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-\d+")


def request_time(request_id: str) -> str | None:
    """When a request was made, from its id (``YYYYMMDD-HHMMSS-nnn``, the
    serve's clock), as ``YYYY-MM-DDTHH:MM:SS``; None when the id is no time.

    The run directory's name is not used: runs of one day do not sort in the
    order they ran."""
    match = _REQUEST_TIME.fullmatch(request_id)
    if match is None:
        return None
    y, mo, d, h, mi, s = match.groups()
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}"


def _commit_for(run_dir: Path, serve: str) -> str | None:
    return _first_commit(run_dir / serve / "commit.txt") or _first_commit(
        run_dir / "commit.txt"
    )


def _seats_for(run_dir: Path, serve: str) -> dict[str, str]:
    suffix = serve.removeprefix("serve")
    for name in (f"seats{suffix}.tsv", "seats.tsv"):
        seats = read_tsv(run_dir / name)
        if seats:
            return seats
    return {}


def _ladder_dir_names(serve: str) -> tuple[str, ...]:
    suffix = serve.removeprefix("serve")
    if suffix == "-ladder":
        return ("ladder",)
    return (f"ladder{suffix}",) if suffix else ()


def _ladder_serves(run_dir: Path) -> list[str]:
    """Serve directories that ran the 13-turn ladder (a sibling ladder dir)."""
    found = []
    for serve in sorted(p.name for p in run_dir.glob("serve*") if p.is_dir()):
        if any((run_dir / name).is_dir() for name in _ladder_dir_names(serve)):
            found.append(serve)
    return found


@dataclass
class _Request:
    turn_id: str
    real_path: str
    rows: list[Row]
    skips: list[tuple[str, str]]
    rounds: int


def _no_rounds_reason(doc: dict[str, Any]) -> str:
    """Why a request has no build rounds, from its status and deliverable.

    A deliverable with `finish` false is a call handed back to the client
    (read, glob, run, write); `finish` true is the final answer. A suspended
    request has no deliverable. Anything else is not guessed at.
    """
    if doc.get("status") == "suspended":
        return SKIP_CLIENT_CALL
    deliverable = doc.get("deliverable")
    try:
        value = json.loads(deliverable) if isinstance(deliverable, str) else None
    except ValueError:
        value = None
    finish = value.get("finish") if isinstance(value, dict) else None
    if finish is False:
        return SKIP_CLIENT_CALL
    if finish is True:
        return SKIP_FINAL_ANSWER
    return SKIP_NO_ROUNDS


def _read_request(
    path: Path, runs_dir: Path, run: str, serve: str, extraction: Extraction
) -> _Request | None:
    where = str(path.relative_to(runs_dir))
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = None
    if not isinstance(doc, dict):
        extraction.skip(SKIP_UNREADABLE, where)
        return None
    iterations = doc.get("loop_iterations")
    if not iterations or not isinstance(iterations, list):
        extraction.skip(_no_rounds_reason(doc), where)
        return None
    if [
        it.get("iteration") if isinstance(it, dict) else None for it in iterations
    ] != list(range(1, len(iterations) + 1)):
        extraction.skip(SKIP_ITERATION_ORDER, where)
        return None
    real = Path(os.path.realpath(path))
    request_id = real.parent.name
    request = _Request(
        f"{run}/{serve}/{request_id}", str(real), [], [], len(iterations)
    )
    for number, iteration in enumerate(iterations, 1):
        shape, nodes, routed = _shape_and_nodes(iteration.get("results") or {})
        row = _round_row(nodes, shape, routed)
        if isinstance(row, str):
            request.skips.append((row, f"{where} round {number}"))
            continue
        row.update(round=number, request_id=request_id, turn_id=request.turn_id)
        request.rows.append(row)
    return request


def _traffic(serve: str, ladder: bool) -> str:
    """ladder (a ladder serve), probe (a serve named probe), else unclassified."""
    if ladder:
        return "ladder"
    return "probe" if "probe" in serve else "unclassified"


def _finish_request(request: _Request, run_dir: Path, serve: str, ladder: bool) -> None:
    run = run_dir.name
    last_read = bool(request.rows) and request.rows[-1]["round"] == request.rounds
    final = request.rows[-1]["accept"] if last_read else None
    commit = _commit_for(run_dir, serve)
    seats = _seats_for(run_dir, serve)
    for row in request.rows:
        row.update(
            run=run,
            date=run[:10],
            at=request_time(str(row.get("request_id") or "")),
            commit=commit,
            source="live",
            serve=serve,
            rounds_in_turn=request.rounds,
            turn_accepted=final,
            seats=seats,
            ladder_id=f"{run}/{serve}" if ladder else None,
            traffic=_traffic(serve, ladder),
        )


def _live_rows(run_dir: Path, runs_dir: Path, extraction: Extraction) -> None:
    run = run_dir.name
    ladders = _ladder_serves(run_dir)
    refused_before = extraction.skipped[SKIP_ITERATION_ORDER]
    paths = sorted(glob.glob(str(run_dir / "**" / "execution.json"), recursive=True))
    by_turn: dict[str, list[_Request]] = {}
    seen: set[str] = set()
    for name in paths:
        path = Path(name)
        rel = path.relative_to(run_dir).as_posix()
        if not _SERVING.search(rel):
            extraction.skip(SKIP_OUTSIDE_SERVING, str(path.relative_to(runs_dir)))
            continue
        real = os.path.realpath(path)
        if real in seen:
            extraction.skip(SKIP_DUPLICATE, str(path.relative_to(runs_dir)))
            continue
        seen.add(real)
        serve = rel.split("/")[0]
        request = _read_request(path, runs_dir, run, serve, extraction)
        if request is not None:
            by_turn.setdefault(request.turn_id, []).append(request)
    recorded = (
        bool(by_turn) or extraction.skipped[SKIP_ITERATION_ORDER] > refused_before
    )
    if recorded:
        extraction.ladders.extend(f"{run}/{serve}" for serve in ladders)
    elif ladders:
        extraction.notes[NOTE_LADDER_NO_RECORDS] += len(ladders)
    for turn_id, requests in by_turn.items():
        if len(requests) > 1:
            extraction.skip(SKIP_SPLIT_TURN, turn_id)
            continue
        request = requests[0]
        serve = turn_id.split("/")[1]
        _finish_request(request, run_dir, serve, serve in ladders)
        extraction.rows.extend(request.rows)
        for reason, where in request.skips:
            extraction.skip(reason, where)


def _edit_shape_rows(run_dir: Path, runs_dir: Path, extraction: Extraction) -> None:
    scores_path = run_dir / "results" / "scores.json"
    if not scores_path.exists():
        return
    run = run_dir.name
    try:
        scores = json.loads(scores_path.read_text())
        verdict = {(s["arm"], s["input"], s["i"]): s for s in scores}
    except (OSError, ValueError, KeyError, TypeError):
        extraction.skip(SKIP_EDIT_UNREADABLE, str(scores_path.relative_to(runs_dir)))
        return
    seats = read_tsv(run_dir / "seats.tsv")
    commit = _commit_for(run_dir, "serve")
    for path in sorted((run_dir / "results").glob("*/*/*.json")):
        where = str(path.relative_to(runs_dir))
        try:
            record = json.loads(path.read_text())
            nodes = record["result"]["results"]
            arm, input_name, index = record["arm"], record["input_name"], record["i"]
        except (OSError, ValueError, KeyError, TypeError):
            extraction.skip(SKIP_EDIT_UNREADABLE, where)
            continue
        row = _round_row(nodes, arm, True)
        if isinstance(row, str):
            extraction.skip(SKIP_EDIT_NO_GATHER, f"{where} ({row})")
            continue
        score = verdict.get((arm, input_name, index))
        if score is None:
            extraction.notes[NOTE_NO_SCORE_ROW] += 1
        request_id = f"{arm}/{input_name}/{index}"
        row.update(
            run=run,
            date=run[:10],
            at=None,
            commit=commit,
            source="edit-shapes",
            serve="serve",
            request_id=request_id,
            turn_id=f"{run}/{request_id}",
            round=1,
            rounds_in_turn=1,
            turn_accepted=row["accept"],
            seats=seats,
            ladder_id=None,
            traffic="edit-shapes",
            input_name=input_name,
            oracle_correct=None if score is None else bool(score.get("correct")),
            oracle_verdict=None if score is None else score.get("verdict"),
        )
        extraction.rows.append(row)


def extract_runs(runs_dir: Path, run_globs: Sequence[str] = ("*",)) -> Extraction:
    """One row per recorded round under every run directory matching a glob."""
    extraction = Extraction()
    names = sorted(
        p.name
        for p in runs_dir.iterdir()
        if p.is_dir() and any(p.match(g) for g in run_globs)
    )
    for name in names:
        extraction.runs.append(name)
        _live_rows(runs_dir / name, runs_dir, extraction)
        _edit_shape_rows(runs_dir / name, runs_dir, extraction)
    return extraction


def meta_path(rows_path: Path) -> Path:
    return rows_path.with_name(rows_path.stem + ".meta.json")


def write_rows(path: Path, extraction: Extraction) -> None:
    """Write the rows (replacing any earlier file) and a sidecar of counts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in extraction.rows))
    meta = {
        "runs": extraction.runs,
        "ladders": extraction.ladders,
        "ladder_turns": LADDER_TURNS,
        "skipped": {
            reason: {"count": count, "examples": extraction.examples[reason]}
            for reason, count in extraction.skipped.items()
        },
        "notes": dict(extraction.notes),
    }
    meta_path(path).write_text(json.dumps(meta, indent=2) + "\n")


def load_meta(rows_path: Path) -> dict[str, Any] | None:
    """The sidecar written beside the rows, or None when there is none."""
    path = meta_path(rows_path)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path}: not a JSON object")
    return value


def load_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            value = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}: line {number} is not JSON") from error
        if not isinstance(value, dict):
            raise ValueError(f"{path}: line {number} is not an object")
        rows.append(value)
    return rows


def format_extraction(extraction: Extraction, out: Path) -> str:
    lines = [
        f"wrote {len(extraction.rows)} rounds from {len(extraction.runs)} runs to {out}"
    ]
    for reason, count in extraction.skipped.items():
        lines.append(f"  not read: {count} x {reason}")
        lines.extend(f"    e.g. {name}" for name in extraction.examples[reason])
    lines.extend(f"  note: {n} x {text}" for text, n in extraction.notes.items())
    unknown = Counter(
        f"{key}={row[key]}"
        for row in extraction.rows
        for key, bad in (
            ("shape", str(row["shape"]).startswith("unknown:")),
            ("ask_kind", row["ask_kind"] == "other"),
            ("reason_class", row["reason_class"] == "other"),
        )
        if bad
    )
    lines.extend(f"  unrecognized: {n} x {text}" for text, n in unknown.items())
    inferred = sum(
        str(r["kind_source"]).startswith("inferred:") for r in extraction.rows
    )
    lines.append(f"  ask kind inferred (no prior_status): {inferred}")
    lines.append(f"  ladders: {len(extraction.ladders)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="write one JSON line per round")
    extract.add_argument("runs_dir", type=Path)
    extract.add_argument("--out", type=Path, default=DEFAULT_OUT)
    extract.add_argument(
        "--run", action="append", dest="runs", help="run directory glob (repeatable)"
    )
    tables = commands.add_parser("tables", help="print the outcome tables")
    tables.add_argument("rows", type=Path)
    tables.add_argument(
        "--exclude-inferred",
        action="store_true",
        help="leave out rows whose ask kind was inferred (no prior_status)",
    )
    rates = commands.add_parser("rates", help="how often a situation occurs")
    rates.add_argument("rows", type=Path)
    rates.add_argument("--shape")
    rates.add_argument("--ask-kind")
    rates.add_argument("--round", type=int, dest="round_number")
    rates.add_argument("--reason-class")
    rates.add_argument("--target-file")
    rates.add_argument("--ask-contains")
    rates.add_argument(
        "--since",
        help="only requests made at or after this time, for example "
        "2026-11-30T12 (read from the request id; run names do not sort in time)",
    )
    rates.add_argument(
        "--traffic",
        choices=["ladder", "probe", "edit-shapes", "unclassified"],
        help="only rows from this kind of serve (default all)",
    )
    rates.add_argument(
        "--source",
        choices=["live", "edit-shapes", "all"],
        default="live",
        help="which rows to count (default live)",
    )
    args = parser.parse_args(argv)
    if args.command == "extract":
        extraction = extract_runs(args.runs_dir, args.runs or ["*"])
        write_rows(args.out, extraction)
        print(format_extraction(extraction, args.out))
        return 0
    rows = load_rows(args.rows)
    meta = load_meta(args.rows)
    if args.command == "tables":
        print(format_tables(rows, meta, args.exclude_inferred))
        return 0
    filters = Filters(
        shape=args.shape,
        ask_kind=args.ask_kind,
        round_number=args.round_number,
        reason_class=args.reason_class,
        target_file=args.target_file,
        ask_contains=args.ask_contains,
        traffic=args.traffic,
        source=None if args.source == "all" else args.source,
        since=args.since,
    )
    print(format_rates(rows, filters, meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
