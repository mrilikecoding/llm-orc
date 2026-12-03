"""Tables and the `rates` query over the outcomes rows.

`format_tables` prints the outcome tables (accept rate by ask kind and
shape, round-2 conversion, refusal reasons, edit-shapes oracle verdicts).
`format_rates` answers one question for a described situation: how often
does it occur. It does not say whether a change would flip the outcome;
that number depends on the change and belongs to whoever proposes it.

Anything a rule could not place is printed with its count under
UNRECOGNIZED, never folded into a named category.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from benchmarks.agentic_serving.stats import wilson_interval

Row = dict[str, Any]
Meta = dict[str, Any]

MIN_CELL = 5
DEFAULT_LADDER_TURNS = 13
MAX_ASKS_SHOWN = 20


def _percent(part: int, whole: int) -> int:
    """Percent rounded to nearest (not down: 1999/2000 is 100%, not 99%)."""
    return int(100 * part / whole + 0.5)


def _pct_text(part: int, whole: int) -> str:
    """Percent text; a rate rounding to 0 or 100 but not equal says so."""
    value = _percent(part, whole)
    if value == 0 and part > 0:
        return "<1%"
    if value == 100 and part < whole:
        return ">99%"
    return f"{value}%"


def _bound(value: float) -> str:
    return f"{100 * min(1.0, max(0.0, value)):.0f}%"


def _cell(accepted: int, total: int) -> str:
    if total == 0:
        return "-"
    if total < MIN_CELL:
        return f"n={total}"
    return f"{accepted}/{total} ({_pct_text(accepted, total)})"


def _grid(title: str, rows: list[list[Any]]) -> str:
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = [f"\n## {title}"]
    for index, row in enumerate(rows):
        lines.append(
            "  ".join(
                str(c).ljust(w) for c, w in zip(row, widths, strict=True)
            ).rstrip()
        )
        if index == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _by_shape(live: list[Row]) -> str:
    rounds = Counter(r["shape"] for r in live)
    first = Counter(r["shape"] for r in live if r["round"] == 1)
    accepted = Counter(r["shape"] for r in live if r["accept"])
    table: list[list[Any]] = [["shape", "rounds", "accepted", "turns (round-1 shape)"]]
    for shape in sorted(rounds):
        table.append([shape, rounds[shape], accepted[shape], first[shape]])
    turns = len({r["turn_id"] for r in live})
    table.append(["all", len(live), sum(accepted.values()), turns])
    sizes = Counter(r["rounds_in_turn"] for r in live if r["round"] == 1)
    return (
        _grid("Rounds and turns by shape (live runs)", table)
        + f"\nturns by round count: {dict(sorted(sizes.items()))}"
    )


def _accept_by_kind(live: list[Row], title: str) -> str:
    shapes = sorted({r["shape"] for r in live})
    kinds = sorted({r["ask_kind"] for r in live})
    tally: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in live:
        cell = tally[(r["ask_kind"], r["shape"])]
        cell[0] += r["accept"]
        cell[1] += 1
    table: list[list[Any]] = [["ask kind", *shapes]]
    for kind in kinds:
        table.append([kind, *(_cell(*tally[(kind, s)]) for s in shapes)])
    return _grid(
        f"Accept rate, ask kind x shape, {title} (cells under {MIN_CELL} show n)",
        table,
    )


def _reasons_by_shape(live: list[Row]) -> str:
    refused = [r for r in live if not r["accept"]]
    shapes = sorted({r["shape"] for r in live})
    classes = sorted({r["reason_class"] for r in refused})
    tally = Counter((r["reason_class"], r["shape"]) for r in refused)
    table: list[list[Any]] = [["reason class", *shapes]]
    for name in classes:
        table.append([name, *(tally[(name, s)] or "-" for s in shapes)])
    return _grid("Refusal reason class x shape (rounds)", table)


def _round_two(live: list[Row]) -> str:
    turns: dict[str, dict[int, Row]] = defaultdict(dict)
    for r in live:
        turns[r["turn_id"]][r["round"]] = r
    pairs = [
        (t[1], t[2])
        for t in turns.values()
        if len(t) == 2 and t[1]["rounds_in_turn"] == 2
    ]
    lines = [
        f"\n## Two-round turns: {len(pairs)}",
        f"round-1 accepted among them: {sum(1 for a, _ in pairs if a['accept'])}",
    ]
    keys: list[tuple[str, Callable[[Row, Row], str]]] = [
        ("round-1 reason class", lambda a, b: str(a["reason_class"])),
        ("round-2 shape", lambda a, b: str(b["shape"])),
        (
            "round-1 shape -> round-2 shape",
            lambda a, b: f"{a['shape']} -> {b['shape']}",
        ),
    ]
    for label, key in keys:
        tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for a, b in pairs:
            cell = tally[key(a, b)]
            cell[0] += b["accept"]
            cell[1] += 1
        table: list[list[Any]] = [[label, "round 2 accepted"]]
        table.extend([name, _cell(*tally[name])] for name in sorted(tally))
        lines.append(_grid(f"Round-2 conversion by {label}", table))
    return "\n".join(lines)


def _edit_shapes(rows: list[Row]) -> str:
    edits = [r for r in rows if r["source"] == "edit-shapes"]
    if not edits:
        return ""
    tally: dict[str, Counter[str]] = defaultdict(Counter)
    for r in edits:
        ok = r.get("oracle_correct")
        if ok is None:
            key = "no-oracle-row"
        elif r["accept"]:
            key = "accepted+correct" if ok else "accepted+wrong"
        else:
            key = "refused+correct" if ok else "refused+wrong"
        tally[r["shape"]][key] += 1
    columns = [
        "accepted+correct",
        "accepted+wrong",
        "refused+correct",
        "refused+wrong",
        "no-oracle-row",
    ]
    table: list[list[Any]] = [["arm", "n", *columns]]
    for arm in sorted(tally):
        table.append([arm, sum(tally[arm].values()), *(tally[arm][c] for c in columns)])
    return _grid("Edit-shapes records (oracle verdict from scores.json)", table)


def _unrecognized(rows: list[Row]) -> str:
    found: Counter[str] = Counter()
    for r in rows:
        if str(r["shape"]).startswith("unknown:"):
            found[f"shape {r['shape']}"] += 1
        if r["ask_kind"] == "other":
            found["ask kind other"] += 1
        if r["reason_class"] == "other":
            found["reason class other"] += 1
    if not found:
        return ""
    lines = ["\n## UNRECOGNIZED (no rule placed these in a named category)"]
    lines.extend(f"{name}: {count}" for name, count in sorted(found.items()))
    return "\n".join(lines)


def _is_inferred(row: Row) -> bool:
    return str(row.get("kind_source", "")).startswith("inferred:")


def format_tables(
    rows: Sequence[Row], meta: Meta | None = None, exclude_inferred: bool = False
) -> str:
    inferred = sum(_is_inferred(r) for r in rows)
    kept = [r for r in rows if not (exclude_inferred and _is_inferred(r))]
    live = [r for r in kept if r["source"] == "live"]
    if not kept:
        return "0 rounds"
    out = [
        f"{len(kept)} rounds ({len(live)} live), "
        f"{len({r['turn_id'] for r in kept})} turns"
    ]
    if inferred:
        state = "excluded" if exclude_inferred else "included"
        out.append(f"ask kind inferred for {inferred} rows ({state})")
    for reason, entry in ((meta or {}).get("skipped") or {}).items():
        out.append(f"not read: {entry['count']} x {reason}")
    if live:
        out.append(_by_shape(live))
        out.append(_accept_by_kind(live, "all rounds"))
        out.append(
            _accept_by_kind([r for r in live if r["round"] == 1], "round 1 only")
        )
        out.append(
            _accept_by_kind([r for r in live if r["round"] == 2], "round 2 only")
        )
        out.append(_reasons_by_shape(live))
        out.append(_round_two(live))
    out.append(_edit_shapes(kept))
    out.append(_unrecognized(kept))
    return "\n".join(part for part in out if part)


@dataclass(frozen=True)
class Filters:
    """Row filters for `format_rates`; an unset field matches every row."""

    shape: str | None = None
    ask_kind: str | None = None
    round_number: int | None = None
    reason_class: str | None = None
    target_file: str | None = None
    ask_contains: str | None = None
    traffic: str | None = None
    source: str | None = "live"
    #: Only requests made at or after this time (the row's ``at``, read from
    #: the request id; a prefix such as ``2026-11-30T12`` is enough). It
    #: narrows the SCOPE, ladders included, so a rate is not pooled over runs
    #: of an older gate. Run names are not used: they do not sort in time.
    since: str | None = None

    def describe(self) -> str:
        parts = [
            f"{name}={value}"
            for name, value in (
                ("since", self.since),
                ("shape", self.shape),
                ("ask kind", self.ask_kind),
                ("round", self.round_number),
                ("reason class", self.reason_class),
                ("target file", self.target_file),
                ("ask contains", self.ask_contains),
                ("traffic", self.traffic),
            )
            if value is not None
        ]
        return ", ".join(parts) or "none"

    def matches(self, row: Row) -> bool:
        return (
            self.shape in (None, row["shape"])
            and self.ask_kind in (None, row["ask_kind"])
            and self.round_number in (None, row["round"])
            and self.reason_class in (None, row["reason_class"])
            and self.target_file in (None, row["target_file"])
            and self.traffic in (None, _traffic(row))
            and (
                self.ask_contains is None
                or self.ask_contains.lower() in str(row["ask"]).lower()
            )
        )


def _traffic(row: Row) -> str:
    """The row's traffic kind; a row that does not say is `unclassified`."""
    return str(row.get("traffic") or "unclassified")


def _check_values(rows: Sequence[Row], filters: Filters) -> None:
    """Refuse a categorical filter value the data never has (a typo)."""
    for label, field_name, value in (
        ("shape", "shape", filters.shape),
        ("ask kind", "ask_kind", filters.ask_kind),
        ("reason class", "reason_class", filters.reason_class),
        ("target file", "target_file", filters.target_file),
    ):
        seen = sorted({str(r[field_name]) for r in rows})
        if value is not None and value not in seen:
            raise ValueError(f"no row has {label} {value!r}; values present: {seen}")


def _ladder_share(
    matched_turns: set[str], rows: Sequence[Row], meta: Meta | None
) -> str:
    ladders = (meta or {}).get("ladders") or []
    if not ladders:
        return (
            "ladder share: not computed (no ladder list for these rows, so the "
            "share of a ladder cannot be told from the rows alone)"
        )
    per_ladder = int((meta or {}).get("ladder_turns") or DEFAULT_LADDER_TURNS)
    ladder_of = {r["turn_id"]: r.get("ladder_id") for r in rows}
    inside = {t for t in matched_turns if ladder_of.get(t) in ladders}
    outside = len(matched_turns) - len(inside)
    total = len(ladders) * per_ladder
    lines = [
        f"ladder share: {len(inside)} of {total} ladder turns "
        f"({len(ladders)} ladders of {per_ladder}), "
        f"{len(inside) / len(ladders):.1f} per ladder",
        "  a turn here is one serve request that ran build rounds, taken as one "
        "ladder turn (not verified); ladder turns that never built stay in the "
        "denominator",
    ]
    if outside:
        lines.append(f"  {outside} matching turn(s) are outside any ladder")
    return "\n".join(lines)


def _at(row: Row) -> str:
    return str(row.get("at") or "")


def _since(rows: Sequence[Row], since: str | None) -> tuple[list[Row], str]:
    """The rows at or after ``since`` and a line about rows with no time.

    A row with no request time cannot be placed: it stays in scope when no
    start is asked for and is left out when one is, and is counted either way.
    """
    unplaced = sum(1 for r in rows if not _at(r))
    if since is None:
        note = (
            f"  {unplaced} row(s) carry no request time and are left in scope"
            if unplaced
            else ""
        )
        return list(rows), note
    kept = [r for r in rows if _at(r) and _at(r) >= since]
    if not kept:
        times = sorted(_at(r) for r in rows if _at(r))
        span = f"{times[0]} to {times[-1]}" if times else "none"
        raise ValueError(f"no request at or after {since!r}; requests span {span}")
    note = (
        f"  {unplaced} row(s) carry no request time and are left out by the since start"
        if unplaced
        else ""
    )
    return kept, note


def _runs_line(scope: Sequence[Row]) -> str:
    """How many runs and commits the scope spans and over what time, on every
    query: a rate pooled over commits can mix gates that refuse different
    things."""
    runs = {str(r["run"]) for r in scope if r.get("run")}
    times = sorted(_at(r) for r in scope if _at(r))
    if not runs:
        return "runs in scope: unknown (no row names a run)"
    commits = {str(r["commit"]) for r in scope if r.get("commit")}
    span = f"requests from {times[0]} to {times[-1]}" if times else "times unknown"
    line = (
        f"runs in scope: {len(runs)}, {span}, "
        f"{len(commits)} commit{'' if len(commits) == 1 else 's'}"
    )
    if len(commits) > 1:
        line += "; rates pooled over runs of different commits can mix different gates"
    return line


def _ladders_in(meta: Meta | None, scope: Sequence[Row]) -> Meta | None:
    """``meta`` with only the ladders that have a row in ``scope``."""
    if meta is None:
        return meta
    present = {r.get("ladder_id") for r in scope}
    ladders = [ladder for ladder in meta.get("ladders") or [] if ladder in present]
    return {**meta, "ladders": ladders}


def _asks_matched(matched: Sequence[Row]) -> list[str]:
    counts = Counter(str(r["ask"]) for r in matched)
    shown = counts.most_common(MAX_ASKS_SHOWN)
    lines = [f"asks matched ({len(counts)} distinct):"]
    lines.extend(f"  {count} x {ask}" for ask, count in shown)
    if len(counts) > len(shown):
        lines.append(f"  {len(counts) - len(shown)} more distinct asks not shown")
    return lines


def _turn_outcome(turn_rows: Sequence[Row]) -> bool | None:
    """The turn's final outcome, or None when it is not known.

    None is never read as refused: a turn whose last round was not read has
    no known outcome.
    """
    values = {r.get("turn_accepted") for r in turn_rows}
    return values.pop() if len(values) == 1 and None not in values else None


def format_rates(rows: Sequence[Row], filters: Filters, meta: Meta | None) -> str:
    """How often a described situation occurs, and how it ended.

    A matching round is a round whose fields pass every filter. A matching
    turn is a turn with at least one matching round, so a turn counts once
    however many of its rounds match. A turn's outcome is how the whole turn
    ended, which may differ from the matching round's own outcome. Rounds of
    one turn are not independent (a refused round 1 produces a round 2), so
    only the turn line carries an interval.
    """
    scope = [r for r in rows if filters.source in (None, r["source"])]
    scope, unplaced_note = _since(scope, filters.since)
    if filters.since is not None:
        meta = _ladders_in(meta, scope)
    _check_values(scope, filters)
    matched = [r for r in scope if filters.matches(r)]
    by_turn: dict[str, list[Row]] = defaultdict(list)
    for r in matched:
        by_turn[r["turn_id"]].append(r)
    scope_turns = {r["turn_id"] for r in scope}
    label = filters.source or "all"
    rule = "at least one of its rounds matches the filters"
    if filters.round_number is not None:
        rule += f" (round {filters.round_number})"
    outcome_label = (
        " (final outcome, any round)" if filters.round_number is not None else ""
    )
    traffic = Counter(_traffic(turn[0]) for turn in by_turn.values())
    outcomes = [
        _turn_outcome([r for r in scope if r["turn_id"] == turn_id])
        for turn_id in by_turn
    ]
    known = [o for o in outcomes if o is not None]
    unknown = len(outcomes) - len(known)
    if known:
        won = sum(known)
        low, high = wilson_interval(won, len(known))
        turn_rate = (
            f"{won}/{len(known)} ({_pct_text(won, len(known))}, "
            f"95% interval {_bound(low)}-{_bound(high)})"
        )
    else:
        turn_rate = "none (no matching turns)"
    if unknown:
        turn_rate += f"; {unknown} matching turn(s) with unknown outcome not counted"
    accepted = sum(1 for r in matched if r["accept"])
    round_rate = (
        f"{accepted}/{len(matched)} ({_pct_text(accepted, len(matched))}), "
        "rounds are not independent, so no interval"
        if matched
        else "none (no matching rounds)"
    )
    lines = [
        f"situation: {filters.describe()}",
        f"scope: {len(scope)} {label} rounds, {len(scope_turns)} turns",
        _runs_line(scope),
        *([unplaced_note] if unplaced_note else []),
        f"rounds matching: {len(matched)} of {len(scope)}",
        f"turns matching: {len(by_turn)} of {len(scope_turns)} (a turn matches "
        f"when {rule})",
        "matching turns by traffic: "
        + (", ".join(f"{k} {v}" for k, v in sorted(traffic.items())) or "none"),
        _ladder_share(set(by_turn), scope, meta),
        f"turns ended accepted{outcome_label}: {turn_rate}",
        f"rounds accepted: {round_rate}",
    ]
    if filters.ask_contains is not None and matched:
        lines.extend(_asks_matched(matched))
    lines.append(
        "how often the change would flip the outcome is not in the records; "
        "it depends on the change"
    )
    return "\n".join(lines)
