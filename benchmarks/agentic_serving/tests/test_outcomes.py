"""Pins for the outcomes extract: one row per recorded round.

The failure that matters in measurement code is a confident wrong number,
so most pins here are about input the rules do not recognize: it must land
in a named bucket or a counted skip, never in a real category.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.agentic_serving import outcomes
from benchmarks.agentic_serving.outcomes import (
    SKIP_CLIENT_CALL,
    SKIP_DUPLICATE,
    SKIP_FINAL_ANSWER,
    SKIP_NO_ACCEPT_GATE,
    SKIP_NO_BOOLEAN_ACCEPT,
    SKIP_NO_GATHER,
    SKIP_NO_ROUNDS,
    SKIP_OUTSIDE_SERVING,
    SKIP_SPLIT_TURN,
    SKIP_UNREADABLE,
    extract_runs,
    load_rows,
    write_rows,
)
from benchmarks.agentic_serving.tests.outcomes_fixtures import (
    routed_round,
    unrouted_round,
    write_request,
)

RUN = "2026-11-30-sample-live"


def _skipped(extraction: outcomes.Extraction, reason: str) -> int:
    return extraction.skipped[reason]


def test_one_row_per_round_with_turn_fields(tmp_path: Path) -> None:
    write_request(
        tmp_path,
        RUN,
        "serve-1",
        "20261130-100000-001",
        [
            routed_round(1, accept=False, reason="tests did not pass"),
            routed_round(2, "build-code-round", accept=True),
        ],
    )

    rows = extract_runs(tmp_path).rows

    assert [(r["round"], r["rounds_in_turn"]) for r in rows] == [(1, 2), (2, 2)]
    assert [r["shape"] for r in rows] == ["tests-first", "held-code-only"]
    assert {r["turn_id"] for r in rows} == {f"{RUN}/serve-1/20261130-100000-001"}
    assert [r["turn_accepted"] for r in rows] == [True, True]
    assert rows[0]["date"] == "2026-11-30"
    assert rows[0]["source"] == "live"


@pytest.mark.parametrize(
    ("target", "shape"),
    [
        ("build-gated-round", "tests-first"),
        ("build-code-first-round", "code-first"),
        ("build-code-round", "held-code-only"),
        ("build-new-round", "unknown:build-new-round"),
        ("", "unknown:"),
    ],
)
def test_route_target_maps_to_shape_or_a_named_unknown(
    tmp_path: Path, target: str, shape: str
) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(1, target)])

    assert extract_runs(tmp_path).rows[0]["shape"] == shape


def test_round_without_route_is_tests_only(tmp_path: Path) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", [unrouted_round(1)])

    row = extract_runs(tmp_path).rows[0]

    assert (row["shape"], row["ask_kind"]) == ("tests-only", "tests-only")


@pytest.mark.parametrize(
    ("kwargs", "kind", "source"),
    [
        ({"existing_tests": "def test_x(): ..."}, "fix-led-existing", "existing_tests"),
        ({"prior_status": "new"}, "new-file", "prior_status"),
        ({"prior_status": "known"}, "edit-known", "prior_status"),
        ({"prior_status": "unknown"}, "edit-unknown", "prior_status"),
        (
            {"prior_status": None, "prior_surface": "def f(): ..."},
            "edit-known",
            "inferred:prior_surface",
        ),
        ({"prior_status": None}, "new-file", "inferred:no_prior_surface"),
        (
            {"prior_status": "brand-new"},
            "other",
            "unrecognized:prior_status=brand-new",
        ),
    ],
)
def test_ask_kind_rules_and_their_marker(
    tmp_path: Path, kwargs: dict[str, Any], kind: str, source: str
) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(1, **kwargs)])

    row = extract_runs(tmp_path).rows[0]

    assert (row["ask_kind"], row["kind_source"]) == (kind, source)


@pytest.mark.parametrize(
    ("accept", "reason", "reason_class"),
    [
        (True, "tests pass", "accepted"),
        (False, "the candidate no longer defines add", "dropped-definitions"),
        (False, "returned exactly as it was", "no-change"),
        (False, "tests pass as it was before this change", "tests-pass-on-prior"),
        (False, "the tests never exercise the change", "tests-never-exercise"),
        (False, "tests did not pass and are inadequate", "failed-and-inadequate"),
        (False, "tests did not pass", "tests-failed"),
        (False, "tests are inadequate", "tests-inadequate"),
        (False, "a reason nobody has seen", "other"),
    ],
)
def test_reason_classes_with_an_explicit_other(
    tmp_path: Path, accept: bool, reason: str, reason_class: str
) -> None:
    write_request(
        tmp_path, RUN, "serve-1", "r1", [routed_round(1, accept=accept, reason=reason)]
    )

    row = extract_runs(tmp_path).rows[0]

    assert (row["accept"], row["reason_class"]) == (accept, reason_class)


def test_ask_is_first_line_without_the_retry_note(tmp_path: Path) -> None:
    ask = "add a thing\nmore detail\n\n[Previous round rejected: nope]"
    write_request(
        tmp_path,
        RUN,
        "serve-1",
        "r1",
        [routed_round(1, ask=ask, requirement="add a thing")],
    )

    row = extract_runs(tmp_path).rows[0]

    assert row["ask"] == "add a thing"
    assert row["retry_note"] is False


def test_retry_note_is_read_from_the_requirement(tmp_path: Path) -> None:
    requirement = "add a thing\n\n[Previous round rejected: nope]"
    write_request(
        tmp_path, RUN, "serve-1", "r1", [routed_round(1, requirement=requirement)]
    )

    assert extract_runs(tmp_path).rows[0]["retry_note"] is True


def test_round_without_gather_is_skipped_and_counted(tmp_path: Path) -> None:
    path = write_request(
        tmp_path,
        RUN,
        "serve-1",
        "r1",
        [routed_round(1, accept=False), routed_round(2, gather=False)],
    )

    extraction = extract_runs(tmp_path)

    assert [r["round"] for r in extraction.rows] == [1]
    assert _skipped(extraction, SKIP_NO_GATHER) == 1
    assert extraction.examples[SKIP_NO_GATHER] == [
        str(path.relative_to(tmp_path)) + " round 2"
    ]
    # The last round was not read, so the turn's final outcome is unknown.
    assert extraction.rows[0]["rounds_in_turn"] == 2
    assert extraction.rows[0]["turn_accepted"] is None


def test_round_without_accept_gate_is_skipped_and_counted(tmp_path: Path) -> None:
    round_one = routed_round(1)
    del round_one["results"]["dispatch"]["results"]["accept_gate"]
    write_request(tmp_path, RUN, "serve-1", "r1", [round_one])

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert _skipped(extraction, SKIP_NO_ACCEPT_GATE) == 1


@pytest.mark.parametrize("accept", ["yes", None, 1])
def test_non_boolean_accept_is_skipped_not_coerced(
    tmp_path: Path, accept: object
) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(1, accept=accept)])

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert _skipped(extraction, SKIP_NO_BOOLEAN_ACCEPT) == 1


def test_truncated_execution_json_is_skipped_and_named(tmp_path: Path) -> None:
    path = write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(1)])
    path.write_text(path.read_text()[:40])
    write_request(tmp_path, RUN, "serve-1", "r2", [routed_round(1)])

    extraction = extract_runs(tmp_path)

    assert len(extraction.rows) == 1
    assert _skipped(extraction, SKIP_UNREADABLE) == 1
    assert extraction.examples[SKIP_UNREADABLE] == [str(path.relative_to(tmp_path))]


def test_request_without_rounds_is_counted_not_dropped_silently(
    tmp_path: Path,
) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", None)
    write_request(tmp_path, RUN, "serve-1", "r2", [])

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert _skipped(extraction, SKIP_NO_ROUNDS) == 2


@pytest.mark.parametrize(
    ("status", "deliverable", "reason"),
    [
        ("completed", '{"finish": false, "glob": "py"}', SKIP_CLIENT_CALL),
        ("completed", '{"finish": false, "reads": ["a.py"]}', SKIP_CLIENT_CALL),
        ("suspended", None, SKIP_CLIENT_CALL),
        ("completed", '{"finish": true, "content": "done"}', SKIP_FINAL_ANSWER),
        ("completed", "not json", SKIP_NO_ROUNDS),
        ("completed", '{"other": 1}', SKIP_NO_ROUNDS),
    ],
)
def test_request_without_rounds_is_told_apart_by_its_deliverable(
    tmp_path: Path, status: str, deliverable: str | None, reason: str
) -> None:
    path = write_request(tmp_path, RUN, "serve-1", "r1", None)
    path.write_text(
        json.dumps({"status": status, "deliverable": deliverable, "results": {}})
    )

    extraction = extract_runs(tmp_path)

    assert extraction.skipped == {reason: 1}


@pytest.mark.parametrize(
    ("serve", "ladder_dir", "traffic"),
    [
        ("serve-1", True, "ladder"),
        ("serve-probe", False, "probe"),
        ("serve-probe-2", False, "probe"),
        ("serve-t1", False, "unclassified"),
        ("serve-probe", True, "ladder"),
    ],
)
def test_traffic_kind_of_a_live_row(
    tmp_path: Path, serve: str, ladder_dir: bool, traffic: str
) -> None:
    write_request(tmp_path, RUN, serve, "r1", [routed_round(1)])
    if ladder_dir:
        (tmp_path / RUN / ("ladder" + serve.removeprefix("serve")) / "out").mkdir(
            parents=True
        )

    assert extract_runs(tmp_path).rows[0]["traffic"] == traffic


def test_run_directory_with_zero_build_rounds(tmp_path: Path) -> None:
    (tmp_path / RUN).mkdir()

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert extraction.skipped == {}


def test_symlinked_duplicate_request_counts_once(tmp_path: Path) -> None:
    path = write_request(tmp_path, RUN, "serve-1", "20261130-1", [routed_round(1)])
    (path.parent.parent / "latest").symlink_to(path.parent.name)

    extraction = extract_runs(tmp_path)

    assert len(extraction.rows) == 1
    assert extraction.rows[0]["request_id"] == "20261130-1"
    assert _skipped(extraction, SKIP_DUPLICATE) == 1


def test_extracting_twice_into_the_same_output_does_not_double_rows(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    write_request(runs, RUN, "serve-1", "r1", [routed_round(1)])
    out = tmp_path / "out" / "rounds.jsonl"

    write_rows(out, extract_runs(runs))
    write_rows(out, extract_runs(runs))

    assert len(load_rows(out)) == 1


def test_turn_whose_rounds_are_split_across_files_is_refused(
    tmp_path: Path,
) -> None:
    first = write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(1)])
    copy = first.parent / "backup" / "state" / "artifacts" / "serving" / "r1"
    copy.mkdir(parents=True)
    (copy / "execution.json").write_text(
        json.dumps({"loop_iterations": [routed_round(1, accept=False)]})
    )

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert _skipped(extraction, SKIP_SPLIT_TURN) == 1


def test_iteration_numbers_out_of_order_refuse_the_request(tmp_path: Path) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(2), routed_round(1)])

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert _skipped(extraction, outcomes.SKIP_ITERATION_ORDER) == 1


def test_execution_json_outside_serving_artifacts_is_counted(
    tmp_path: Path,
) -> None:
    stray = tmp_path / RUN / "serve" / "state" / "artifacts" / "other" / "x"
    stray.mkdir(parents=True)
    (stray / "execution.json").write_text("{}")

    extraction = extract_runs(tmp_path)

    assert extraction.rows == []
    assert _skipped(extraction, SKIP_OUTSIDE_SERVING) == 1


def test_run_globs_select_runs(tmp_path: Path) -> None:
    write_request(tmp_path, "2026-11-30-a-live", "serve-1", "r1", [routed_round(1)])
    write_request(tmp_path, "2026-12-01-b-live", "serve-1", "r1", [routed_round(1)])

    rows = extract_runs(tmp_path, ["2026-11-*"]).rows

    assert {r["run"] for r in rows} == {"2026-11-30-a-live"}


def test_ladder_serves_are_recorded_for_the_turn_denominator(
    tmp_path: Path,
) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", [routed_round(1)])
    write_request(tmp_path, RUN, "serve-probe", "r1", [routed_round(1)])
    (tmp_path / RUN / "ladder-1" / "out").mkdir(parents=True)

    extraction = extract_runs(tmp_path)

    by_serve = {r["serve"]: r["ladder_id"] for r in extraction.rows}
    assert by_serve == {"serve-1": f"{RUN}/serve-1", "serve-probe": None}
    assert extraction.ladders == [f"{RUN}/serve-1"]


def test_ladder_serve_with_no_build_rounds_still_counts_as_a_ladder(
    tmp_path: Path,
) -> None:
    write_request(tmp_path, RUN, "serve-1", "r1", None)
    write_request(tmp_path, RUN, "serve-2", "r1", [routed_round(1)])
    (tmp_path / RUN / "ladder-1" / "out").mkdir(parents=True)

    assert extract_runs(tmp_path).ladders == [f"{RUN}/serve-1"]


def test_ladders_of_a_run_that_recorded_no_rounds_are_not_counted(
    tmp_path: Path,
) -> None:
    # Older runs predate round records. Counting their ladders would inflate
    # the denominator of every ladder share.
    write_request(tmp_path, RUN, "serve-1", "r1", None)
    (tmp_path / RUN / "ladder-1" / "out").mkdir(parents=True)

    extraction = extract_runs(tmp_path)

    assert extraction.ladders == []
    assert extraction.notes[outcomes.NOTE_LADDER_NO_RECORDS] == 1


def _edit_run(tmp_path: Path, scores: list[dict[str, object]]) -> None:
    run = tmp_path / "2026-11-29-edit-shapes-2"
    record_dir = run / "results" / "baseline" / "complete-todo"
    record_dir.mkdir(parents=True)
    nodes = routed_round(1)["results"]["dispatch"]["results"]
    record = {
        "arm": "baseline",
        "input_name": "complete-todo",
        "i": 1,
        "result": {"results": nodes},
    }
    (record_dir / "1.json").write_text(json.dumps(record))
    (run / "results" / "scores.json").write_text(json.dumps(scores))


def test_edit_shapes_record_joins_its_oracle_verdict(tmp_path: Path) -> None:
    _edit_run(
        tmp_path,
        [
            {
                "arm": "baseline",
                "input": "complete-todo",
                "i": 1,
                "correct": True,
                "verdict": "ok",
            }
        ],
    )

    row = extract_runs(tmp_path).rows[0]

    assert row["source"] == "edit-shapes"
    assert row["shape"] == "baseline"
    assert (row["oracle_correct"], row["oracle_verdict"]) == (True, "ok")
    assert row["turn_id"] == "2026-11-29-edit-shapes-2/baseline/complete-todo/1"


def extract_edit_row() -> dict[str, Any]:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _edit_run(root, [])
        return extract_runs(root).rows[0]


def test_edit_shapes_record_without_score_row_is_kept_and_counted(
    tmp_path: Path,
) -> None:
    _edit_run(tmp_path, [])

    extraction = extract_runs(tmp_path)

    assert extraction.rows[0]["oracle_correct"] is None
    assert extraction.notes[outcomes.NOTE_NO_SCORE_ROW] == 1


def test_default_output_is_outside_the_repository() -> None:
    repo = Path(outcomes.__file__).resolve().parents[2]

    assert not outcomes.DEFAULT_OUT.resolve().is_relative_to(repo)


def test_module_carries_no_absolute_user_path() -> None:
    source = Path(outcomes.__file__).read_text()

    assert "/Users/" not in source
    assert "/private/" not in source


def test_cli_extract_prints_skips_and_writes_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    write_request(runs, RUN, "serve-1", "r1", [routed_round(1)])
    write_request(runs, RUN, "serve-1", "r2", None)
    out = tmp_path / "rounds.jsonl"

    code = outcomes.main(["extract", str(runs), "--out", str(out)])

    printed = capsys.readouterr().out
    assert code == 0
    assert "wrote 1 rounds" in printed
    assert f"1 x {SKIP_NO_ROUNDS}" in printed
    assert len(load_rows(out)) == 1


def test_load_rows_names_a_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "rounds.jsonl"
    path.write_text('{"a": 1}\nnot json\n')

    with pytest.raises(ValueError, match="line 2"):
        load_rows(path)


def test_a_row_carries_the_time_of_its_request(tmp_path: Path) -> None:
    write_request(tmp_path, RUN, "serve-1", "20261130-100000-001", [routed_round(1)])

    rows = extract_runs(tmp_path).rows

    assert rows[0]["at"] == "2026-11-30T10:00:00"


@pytest.mark.parametrize("request_id", ["latest-copy", "2026113-100000-001", "x"])
def test_a_request_id_that_is_no_time_gives_no_time(
    tmp_path: Path, request_id: str
) -> None:
    write_request(tmp_path, RUN, "serve-1", request_id, [routed_round(1)])

    rows = extract_runs(tmp_path).rows

    # no guess from the run name: a row that cannot be placed says so
    assert rows[0]["at"] is None
