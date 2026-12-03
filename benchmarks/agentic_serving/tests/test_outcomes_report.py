"""Pins for the outcomes tables and the `rates` query.

Rows are built directly (the extract has its own pins), so each expected
number here can be counted by eye.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.agentic_serving import outcomes
from benchmarks.agentic_serving.outcomes_report import (
    Filters,
    format_rates,
    format_tables,
)


def _row(
    turn: str,
    round_number: int = 1,
    *,
    shape: str = "tests-first",
    kind: str = "new-file",
    accept: bool = True,
    reason_class: str | None = None,
    rounds_in_turn: int = 1,
    ask: str = "add a todo function",
    target: str = "todo.py",
    ladder: str | None = None,
    source: str = "live",
    kind_source: str = "prior_status",
    traffic: str = "ladder",
    turn_accepted: bool | None | str = "same",
) -> dict[str, Any]:
    return {
        "turn_id": turn,
        "round": round_number,
        "rounds_in_turn": rounds_in_turn,
        "shape": shape,
        "ask_kind": kind,
        "kind_source": kind_source,
        "accept": accept,
        "reason_class": reason_class or ("accepted" if accept else "tests-failed"),
        "ask": ask,
        "target_file": target,
        "ladder_id": ladder,
        "source": source,
        "traffic": traffic,
        "turn_accepted": accept if turn_accepted == "same" else turn_accepted,
    }


def _two_round_turn(turn: str, converted: bool) -> list[dict[str, Any]]:
    return [
        _row(turn, 1, accept=False, rounds_in_turn=2, kind="edit-known"),
        _row(
            turn,
            2,
            shape="held-code-only",
            kind="edit-known",
            accept=converted,
            rounds_in_turn=2,
        ),
    ]


def test_round_two_conversion_counts_only_complete_two_round_turns() -> None:
    rows = [
        *_two_round_turn("a", True),
        *_two_round_turn("b", False),
        # Round 2 of this turn was not read, so it is not a pair.
        _row("c", 1, accept=False, rounds_in_turn=2),
    ]

    text = format_tables(rows)

    assert "Two-round turns: 2" in text
    assert "tests-failed" in text
    assert "n=2" in text


def test_tables_show_rounds_by_shape_and_accept_cells() -> None:
    rows = [_row(f"t{i}", accept=i < 4) for i in range(6)]

    text = format_tables(rows)

    assert "tests-first" in text
    assert "4/6 (67%)" in text


def test_cells_under_five_show_n() -> None:
    rows = [_row("t1"), _row("t2", accept=False)]

    assert "n=2" in format_tables(rows)


def test_unrecognized_buckets_are_printed_with_their_counts() -> None:
    rows = [
        _row("a", shape="unknown:build-new-round"),
        _row("b", kind="other", kind_source="unrecognized:prior_status=x"),
        _row("c", accept=False, reason_class="other"),
    ]

    text = format_tables(rows)

    assert "UNRECOGNIZED" in text
    assert "shape unknown:build-new-round: 1" in text
    assert "ask kind other: 1" in text
    assert "reason class other: 1" in text


def test_no_unrecognized_section_when_everything_is_recognized() -> None:
    assert "UNRECOGNIZED" not in format_tables([_row("a")])


def test_inferred_kind_rows_are_counted_and_can_be_excluded() -> None:
    rows = [
        _row("a", kind_source="inferred:prior_surface"),
        _row("b"),
        _row("c"),
    ]

    with_inferred = format_tables(rows)
    without = format_tables(rows, exclude_inferred=True)

    assert "ask kind inferred for 1 rows (included)" in with_inferred
    assert "ask kind inferred for 1 rows (excluded)" in without
    assert "2 rounds (2 live)" in without.splitlines()[0]


def test_edit_shapes_table_uses_the_oracle_verdict() -> None:
    row = _row("e", shape="baseline", source="edit-shapes")
    row.update(oracle_correct=True, input_name="complete-todo")

    text = format_tables([row])

    assert "accepted+correct" in text
    assert "baseline" in text


def test_empty_rows_print_a_plain_message() -> None:
    assert format_tables([]).startswith("0 rounds")


def test_meta_skips_are_printed_when_given() -> None:
    meta = {"skipped": {"round without a readable gather node": {"count": 3}}}

    assert "not read: 3 x round without" in format_tables([_row("a")], meta)


LADDER = "run/serve-1"


def _ladder_rows() -> list[dict[str, Any]]:
    return [
        _row("t1", kind="edit-known", accept=False, ladder=LADDER),
        _row("t2", kind="edit-known", accept=True, ladder=LADDER),
        _row("t3", kind="new-file", accept=True, ladder=LADDER),
        _row("t4", kind="edit-known", accept=False, ladder=None),
    ]


META = {"ladders": [LADDER, "run/serve-2"], "ladder_turns": 13}


def test_rates_count_rounds_turns_and_accept_rate() -> None:
    text = format_rates(_ladder_rows(), Filters(ask_kind="edit-known"), META)

    assert "rounds matching: 3 of 4" in text
    assert "turns matching: 3 of 4" in text
    assert "rounds accepted: 1/3" in text


def test_rates_ladder_share_uses_only_ladder_turns() -> None:
    text = format_rates(_ladder_rows(), Filters(ask_kind="edit-known"), META)

    # 2 matching turns in ladder serves, over 2 ladders of 13 turns.
    assert "2 of 26 ladder turns" in text
    assert "1.0 per ladder" in text
    assert "1 matching turn(s) are outside any ladder" in text


def test_rates_say_so_when_there_is_no_ladder_denominator() -> None:
    text = format_rates(_ladder_rows(), Filters(), None)

    assert "ladder share: not computed" in text

    text = format_rates(_ladder_rows(), Filters(), {"ladders": []})

    assert "ladder share: not computed" in text


def test_rates_filters_combine() -> None:
    rows = [
        _row("a", shape="code-first", target="todo.py", ask="add complete_todo"),
        _row("b", shape="code-first", target="store.py", ask="add complete_todo"),
        _row("c", shape="tests-first", target="todo.py", ask="add complete_todo"),
        _row("d", shape="code-first", target="todo.py", ask="add other"),
        _row("e", 2, shape="code-first", target="todo.py", ask="add complete_todo"),
    ]
    filters = Filters(
        shape="code-first",
        round_number=1,
        target_file="todo.py",
        ask_contains="COMPLETE_todo",
    )

    text = format_rates(rows, filters, None)

    assert "rounds matching: 1 of 5" in text


def test_rates_reason_class_filter() -> None:
    rows = [_row("a", accept=False, reason_class="no-change"), _row("b")]

    text = format_rates(rows, Filters(reason_class="no-change"), None)

    assert "rounds matching: 1 of 2" in text
    assert "rounds accepted: 0/1" in text


def test_rates_with_no_matches_have_no_accept_rate() -> None:
    text = format_rates([_row("a")], Filters(ask_contains="nowhere"), None)

    assert "rounds matching: 0 of 1" in text
    assert "turns ended accepted: none (no matching turns)" in text


def test_rates_refuse_a_filter_value_the_data_never_has() -> None:
    with pytest.raises(ValueError, match="tests-frist"):
        format_rates([_row("a")], Filters(shape="tests-frist"), None)


def test_rates_scope_defaults_to_live_rows() -> None:
    rows = [_row("a"), _row("b", source="edit-shapes", shape="baseline")]

    text = format_rates(rows, Filters(), None)

    assert "rounds matching: 1 of 1" in text
    assert "live rounds" in text


def test_tables_and_rates_through_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "rounds.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _ladder_rows()))
    outcomes.meta_path(path).write_text(json.dumps(META))

    assert outcomes.main(["tables", str(path)]) == 0
    assert "Rounds and turns by shape" in capsys.readouterr().out

    code = outcomes.main(["rates", str(path), "--ask-kind", "edit-known"])

    assert code == 0
    assert "rounds matching: 3 of 4" in capsys.readouterr().out


def test_percent_cells_round_to_nearest_not_down() -> None:
    rows = [_row(f"t{i}", accept=i < 1980) for i in range(2000)]

    assert "1980/2000 (99%)" in format_tables(rows)


def test_rates_pin_the_turn_interval_for_a_known_case() -> None:
    rows = [_row(f"t{i}", accept=i < 8) for i in range(10)]

    text = format_rates(rows, Filters(), None)

    assert "turns ended accepted: 8/10 (80%, 95% interval 49%-94%)" in text


def test_rates_count_unknown_turn_outcomes_apart_from_refused() -> None:
    rows = [
        _row("a", accept=True),
        _row("b", accept=False),
        _row("c", accept=False, turn_accepted=None),
    ]

    text = format_rates(rows, Filters(), None)

    assert "turns ended accepted: 1/2" in text
    assert "1 matching turn(s) with unknown outcome not counted" in text


def test_rates_turn_outcome_is_per_turn_not_per_round() -> None:
    rows = [
        _row("a", 1, accept=False, rounds_in_turn=2, turn_accepted=True),
        _row("a", 2, accept=True, rounds_in_turn=2, turn_accepted=True),
    ]

    text = format_rates(rows, Filters(), None)

    assert "turns ended accepted: 1/1" in text
    assert "rounds accepted: 1/2" in text
    assert "rounds are not independent" in text


def test_rates_say_which_round_the_turn_match_used() -> None:
    text = format_rates([_row("a")], Filters(round_number=1), None)

    assert "at least one of its rounds matches the filters (round 1)" in text


def test_rates_refuse_a_target_file_the_data_never_has() -> None:
    with pytest.raises(ValueError, match="nowhere.py"):
        format_rates([_row("a")], Filters(target_file="nowhere.py"), None)


def test_rates_list_the_ask_texts_the_substring_caught() -> None:
    rows = [
        _row("a", ask="add todo"),
        _row("b", ask="add todo"),
        _row("c", ask="add complete_todo"),
        _row("d", ask="unrelated"),
    ]

    text = format_rates(rows, Filters(ask_contains="todo"), None)

    assert "2 x add todo" in text
    assert "1 x add complete_todo" in text
    assert "unrelated" not in text.split("asks matched")[1]


def test_rates_cap_the_ask_list_and_say_how_many_more() -> None:
    rows = [_row(f"t{i}", ask=f"ask {i:02d}") for i in range(23)]

    text = format_rates(rows, Filters(ask_contains="ask"), None)

    assert "3 more distinct asks not shown" in text


def test_rates_split_matching_turns_by_traffic() -> None:
    rows = [
        _row("a", traffic="ladder"),
        _row("b", traffic="probe"),
        _row("c", traffic="probe"),
        _row("d", traffic="unclassified"),
    ]

    text = format_rates(rows, Filters(), None)

    assert "matching turns by traffic: ladder 1, probe 2, unclassified 1" in text


def test_rates_traffic_filter_selects_one_kind() -> None:
    rows = [_row("a", traffic="ladder"), _row("b", traffic="probe")]

    text = format_rates(rows, Filters(traffic="probe"), None)

    assert "rounds matching: 1 of 2" in text


def test_row_without_a_traffic_field_is_unclassified_not_ladder() -> None:
    row = _row("a")
    del row["traffic"]

    text = format_rates([row], Filters(), None)

    assert "unclassified 1" in text


def test_interval_bounds_are_clamped_for_zero_and_all() -> None:
    none = format_rates(
        [_row(f"t{i}", accept=False) for i in range(7)], Filters(), None
    )
    every = format_rates([_row(f"t{i}") for i in range(20)], Filters(), None)

    assert "0/7 (0%, 95% interval 0%-35%)" in none
    assert "20/20 (100%, 95% interval 84%-100%)" in every


def test_unknown_turn_outcome_changes_the_denominator_not_the_refusals() -> None:
    rows = [
        _row("a", accept=True),
        _row("b", accept=False, turn_accepted=None),
        _row("c", accept=False, turn_accepted=None),
    ]

    text = format_rates(rows, Filters(), None)

    # Read as refused, this would be 1/3 with no unknown count.
    assert "turns ended accepted: 1/1 (100%" in text
    assert "2 matching turn(s) with unknown outcome not counted" in text


def test_turns_matching_counts_a_two_round_turn_once() -> None:
    rows = [
        _row("a", 1, accept=False, rounds_in_turn=2, turn_accepted=True),
        _row("a", 2, accept=True, rounds_in_turn=2, turn_accepted=True),
    ]

    text = format_rates(rows, Filters(), None)

    assert "rounds matching: 2 of 2" in text
    assert "turns matching: 1 of 1" in text


def test_edit_shapes_rows_report_their_own_traffic() -> None:
    row = outcomes_edit_row()

    assert row["traffic"] == "edit-shapes"


def outcomes_edit_row() -> dict[str, Any]:
    from benchmarks.agentic_serving.tests.test_outcomes import extract_edit_row

    return extract_edit_row()


def test_percent_cells_mark_what_rounding_would_hide() -> None:
    low = [_row(f"t{i}", accept=i == 0) for i in range(1000)]
    high = [_row(f"t{i}", accept=i != 0) for i in range(1000)]

    assert "1/1000 (<1%)" in format_tables(low)
    assert "999/1000 (>99%)" in format_tables(high)
    assert "turns ended accepted: 1/1000 (<1%," in format_rates(low, Filters(), None)
    assert "turns ended accepted: 999/1000 (>99%," in format_rates(
        high, Filters(), None
    )
    assert "0/5 (0%" in format_rates(
        [_row(f"t{i}", accept=False) for i in range(5)], Filters(), None
    )


def test_round_filter_labels_the_turn_line_as_final_outcome() -> None:
    plain = format_rates([_row("a")], Filters(), None)
    rounded = format_rates([_row("a")], Filters(round_number=1), None)

    assert "turns ended accepted: " in plain
    assert "turns ended accepted (final outcome, any round): " in rounded


def _timed_row(
    turn: str, run: str, commit: str, at: str, accept: bool
) -> dict[str, Any]:
    row = _row(turn, ladder=f"{run}/serve-1", accept=accept)
    return {**row, "run": run, "commit": commit, "at": f"2026-11-30T{at}"}


def _two_era_rows() -> list[dict[str, Any]]:
    # the run names sort the other way round from the times: a run's name
    # says nothing reliable about when it ran within a day
    return [
        _timed_row("old-1", "2026-11-30-z", "aaaa1111", "02:02:51", False),
        _timed_row("old-2", "2026-11-30-z", "aaaa1111", "02:40:00", False),
        _timed_row("new-1", "2026-11-30-a", "bbbb2222", "20:15:00", True),
    ]


TWO_ERA_META = {
    "ladders": ["2026-11-30-z/serve-1", "2026-11-30-a/serve-1"],
    "ladder_turns": 13,
}


def test_rates_say_which_times_and_commits_the_scope_spans() -> None:
    text = format_rates(_two_era_rows(), Filters(), TWO_ERA_META)

    assert (
        "runs in scope: 2, requests from 2026-11-30T02:02:51 to "
        "2026-11-30T20:15:00, 2 commits; rates pooled over runs of different "
        "commits can mix different gates"
    ) in text


def test_rates_do_not_warn_about_pooling_within_one_commit() -> None:
    text = format_rates(
        _two_era_rows(), Filters(since="2026-11-30T12:00"), TWO_ERA_META
    )

    assert "runs in scope: 1, requests from 2026-11-30T20:15:00" in text
    assert "1 commit" in text
    assert "pooled" not in text


def test_rates_since_narrows_the_scope_and_the_ladder_denominator() -> None:
    text = format_rates(
        _two_era_rows(), Filters(since="2026-11-30T12:00"), TWO_ERA_META
    )

    assert "situation: since=2026-11-30T12:00" in text
    assert "scope: 1 live rounds, 1 turns" in text
    assert "rounds matching: 1 of 1" in text
    # one ladder is left, so the share is over 13 turns, not 26
    assert "1 of 13 ladder turns (1 ladders of 13)" in text
    assert "turns ended accepted: 1/1" in text


def test_rates_since_goes_by_request_time_not_by_run_name() -> None:
    # "2026-11-30-z" sorts after "2026-11-30-a" but ran first
    text = format_rates(
        _two_era_rows(), Filters(since="2026-11-30T12:00"), TWO_ERA_META
    )

    assert "turns ended accepted: 1/1" in text


def test_rates_since_that_leaves_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="no request at or after '2027-01-01'"):
        format_rates(_two_era_rows(), Filters(since="2027-01-01"), TWO_ERA_META)


def test_rates_rows_without_a_time_are_counted_as_their_own_bucket() -> None:
    rows = [*_two_era_rows(), _row("notime")]

    text = format_rates(rows, Filters(), TWO_ERA_META)

    assert "1 row(s) carry no request time and are left in scope" in text

    text = format_rates(rows, Filters(since="2026-11-30T12:00"), TWO_ERA_META)

    assert "1 row(s) carry no request time and are left out by the since start" in text


def test_rates_since_through_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "rounds.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _two_era_rows()))
    outcomes.meta_path(path).write_text(json.dumps(TWO_ERA_META))

    assert outcomes.main(["rates", str(path), "--since", "2026-11-30T12:00"]) == 0

    assert "scope: 1 live rounds, 1 turns" in capsys.readouterr().out
