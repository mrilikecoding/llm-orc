"""Stock analytics: selections, throughput, levels, value, write-offs and posting.

Every function is pure. Movement lists come first, then the ledger when items
or bins are needed, then today's date when the answer depends on it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import date

from .capacity import room_left, units_in_bin
from .counts import shortfall, writeoff_cents
from .dates import (
    add_days,
    days_between,
    month_key,
    month_range,
    quarter_key,
    week_key,
    year_key,
)
from .models import Bin, Count, Item, Ledger, Movement
from .money import format_money
from .movements import on_hand
from .reorder import needs_reorder, order_quantity, reorder_point

# ------------------------------------------------------------------ selections


def posted_moves(moves: Iterable[Movement]) -> list[Movement]:
    """Movements that have been posted to the books."""
    return [move for move in moves if move.is_posted]


def unposted_moves(moves: Iterable[Movement]) -> list[Movement]:
    """Movements still waiting to be posted."""
    return [move for move in moves if not move.is_posted]


def moves_for_sku(moves: Iterable[Movement], sku: str) -> list[Movement]:
    return [move for move in moves if move.sku == sku]


def moves_for_location(moves: Iterable[Movement], location: str) -> list[Movement]:
    return [move for move in moves if move.location == location]


def moves_between(moves: Iterable[Movement], start: date, end: date) -> list[Movement]:
    """Movements made on or after ``start`` and on or before ``end``."""
    return [move for move in moves if start <= move.moved <= end]


def moves_on(moves: Iterable[Movement], day: date) -> list[Movement]:
    return [move for move in moves if move.moved == day]


def posted_count(moves: Iterable[Movement]) -> int:
    return len(posted_moves(moves))


def unposted_count(moves: Iterable[Movement]) -> int:
    return len(unposted_moves(moves))


def receipts(moves: Iterable[Movement]) -> list[Movement]:
    return [move for move in moves if move.kind == "receive"]


def shipments(moves: Iterable[Movement]) -> list[Movement]:
    return [move for move in moves if move.kind == "ship"]


def adjustments(moves: Iterable[Movement]) -> list[Movement]:
    return [move for move in moves if move.kind == "adjust"]


def late_posted_moves(moves: Iterable[Movement]) -> list[Movement]:
    """Posted movements that were posted after the day they were made."""
    return [
        move for move in moves if move.posted is not None and move.posted > move.moved
    ]


def late_post_count(moves: Iterable[Movement]) -> int:
    return len(late_posted_moves(moves))


def waiting_too_long(
    moves: Iterable[Movement], today: date, days: int = 3
) -> list[Movement]:
    """Unposted movements older than ``days`` days, the oldest first."""
    cutoff = add_days(today, -days)
    waiting = [move for move in unposted_moves(moves) if move.moved < cutoff]
    return sorted(waiting, key=lambda move: (move.moved, move.move_id))


def recent_moves(
    moves: Iterable[Movement], today: date, days: int = 7
) -> list[Movement]:
    """Movements from the last ``days`` days up to today, newest first."""
    start = add_days(today, -days)
    found = [move for move in moves if start <= move.moved <= today]
    return sorted(found, key=lambda move: (move.moved, move.move_id), reverse=True)


# ------------------------------------------------------------------ throughput


def _count_by(
    moves: Iterable[Movement], key: Callable[[Movement], str]
) -> dict[str, int]:
    counts: Counter[str] = Counter(key(move) for move in moves)
    return dict(sorted(counts.items()))


def monthly_throughput(moves: Iterable[Movement]) -> dict[str, int]:
    """Movements per month, by the month the stock was moved."""
    return _count_by(moves, lambda move: month_key(move.moved))


def quarterly_throughput(moves: Iterable[Movement]) -> dict[str, int]:
    return _count_by(moves, lambda move: quarter_key(move.moved))


def yearly_throughput(moves: Iterable[Movement]) -> dict[str, int]:
    return _count_by(moves, lambda move: year_key(move.moved))


def weekday_throughput(moves: Iterable[Movement]) -> dict[str, int]:
    """Movements by the weekday they were made, Monday first."""
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    counts = Counter(names[move.moved.weekday()] for move in moves)
    return {name: counts[name] for name in names if counts[name]}


def busiest_month(moves: Iterable[Movement]) -> str | None:
    """The month with the most movements; the earliest wins a tie."""
    months = monthly_throughput(moves)
    if not months:
        return None
    return max(months, key=lambda key: (months[key], -int(key.replace("-", ""))))


def quietest_month(moves: Iterable[Movement]) -> str | None:
    months = monthly_throughput(moves)
    if not months:
        return None
    return min(months, key=lambda key: (months[key], int(key.replace("-", ""))))


def busiest_weekday(moves: Iterable[Movement]) -> str | None:
    days = weekday_throughput(moves)
    if not days:
        return None
    return max(days, key=lambda name: days[name])


def month_over_month(moves: Iterable[Movement]) -> dict[str, int]:
    """Change in movements from each month to the next, keyed by the later month."""
    months = monthly_throughput(moves)
    keys = list(months)
    return {b: months[b] - months[a] for a, b in zip(keys, keys[1:], strict=False)}


def throughput_filled(
    moves: Sequence[Movement], start: date, end: date
) -> dict[str, int]:
    """Monthly movements for every month from start to end, empty months as 0."""
    months = monthly_throughput(moves)
    return {key: months.get(key, 0) for key in month_range(start, end)}


def throughput_total(moves: Iterable[Movement]) -> int:
    return sum(monthly_throughput(moves).values())


def average_monthly_throughput(moves: Sequence[Movement]) -> float:
    months = monthly_throughput(moves)
    return sum(months.values()) / len(months) if months else 0.0


def daily_throughput(moves: Iterable[Movement]) -> dict[date, int]:
    counts: Counter[date] = Counter(move.moved for move in moves)
    return dict(sorted(counts.items()))


def peak_day(moves: Iterable[Movement]) -> date | None:
    """The day with the most movements; the earliest wins a tie."""
    days = daily_throughput(moves)
    if not days:
        return None
    return max(days, key=lambda day: (days[day], -day.toordinal()))


def weekly_throughput(moves: Iterable[Movement]) -> dict[str, int]:
    """Movements per ISO week, keyed like "2024-W09"."""
    return _count_by(moves, lambda move: week_key(move.moved))


def units_by_month(moves: Iterable[Movement], kind: str) -> dict[str, int]:
    """Units moved per month for one kind of movement (receive, ship, adjust)."""
    totals: Counter[str] = Counter()
    for move in moves:
        if move.kind == kind:
            totals[month_key(move.moved)] += move.quantity
    return dict(sorted(totals.items()))


# ------------------------------------------------------------------ items


def move_counts_by_sku(moves: Iterable[Movement]) -> Counter[str]:
    return Counter(move.sku for move in moves)


def most_moved(
    ledger: Ledger, moves: Iterable[Movement], limit: int = 5
) -> list[tuple[Item, int]]:
    """Items with the most movements first; ties go to the name that sorts first."""
    counts = move_counts_by_sku(moves)
    ranked = sorted(
        ((ledger.items[s], n) for s, n in counts.items() if s in ledger.items),
        key=lambda pair: (-pair[1], pair[0].name),
    )
    return ranked[:limit]


def never_moved(ledger: Ledger, moves: Iterable[Movement]) -> list[Item]:
    seen = {move.sku for move in moves}
    return sorted(
        (i for i in ledger.items.values() if i.sku not in seen),
        key=lambda i: i.name,
    )


def category_counts(ledger: Ledger, moves: Iterable[Movement]) -> dict[str, int]:
    """Movements per category of the item moved."""
    counts: Counter[str] = Counter(
        ledger.items[move.sku].category for move in moves if move.sku in ledger.items
    )
    return dict(sorted(counts.items()))


def location_counts(moves: Iterable[Movement]) -> dict[str, int]:
    counts: Counter[str] = Counter(move.location for move in moves)
    return dict(sorted(counts.items()))


def popular_category(ledger: Ledger, moves: Iterable[Movement]) -> str | None:
    counts = category_counts(ledger, moves)
    if not counts:
        return None
    return max(sorted(counts), key=lambda category: counts[category])


def busiest_location(moves: Iterable[Movement]) -> str | None:
    counts = location_counts(moves)
    if not counts:
        return None
    return max(sorted(counts), key=lambda code: counts[code])


def idle_items(
    ledger: Ledger, moves: Sequence[Movement], today: date, days: int
) -> list[Item]:
    """Items with no movement in the last ``days`` days (never moved counts)."""
    cutoff = add_days(today, -days)
    recent = {move.sku for move in moves if move.moved >= cutoff}
    return sorted(
        (i for i in ledger.items.values() if i.sku not in recent),
        key=lambda i: i.name,
    )


def average_moves_per_item(ledger: Ledger, moves: Sequence[Movement]) -> float:
    return len(moves) / len(ledger.items) if ledger.items else 0.0


def category_share(ledger: Ledger, moves: Sequence[Movement]) -> dict[str, float]:
    """Each category's share of all movements, as fractions that add up to 1."""
    counts = category_counts(ledger, moves)
    total = sum(counts.values())
    return {category: n / total for category, n in counts.items()} if total else {}


def units_shipped_by_sku(moves: Iterable[Movement]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for move in shipments(moves):
        totals[move.sku] += move.quantity
    return dict(sorted(totals.items()))


def units_received_by_sku(moves: Iterable[Movement]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for move in receipts(moves):
        totals[move.sku] += move.quantity
    return dict(sorted(totals.items()))


def net_change(moves: Iterable[Movement]) -> int:
    """Units gained (positive) or lost (negative) over the movements."""
    return sum(move.signed_quantity for move in moves)


def best_sellers(
    ledger: Ledger, moves: Iterable[Movement], limit: int = 5
) -> list[tuple[Item, int]]:
    """Items with the most units shipped first; ties go to the name that sorts first."""
    shipped = units_shipped_by_sku(moves)
    ranked = sorted(
        ((ledger.items[s], n) for s, n in shipped.items() if s in ledger.items),
        key=lambda pair: (-pair[1], pair[0].name),
    )
    return ranked[:limit]


# ------------------------------------------------------------------ stock levels


def on_hand_by_sku(ledger: Ledger) -> dict[str, int]:
    """Units in the building per item, for every item in the ledger."""
    return {sku: on_hand(ledger.moves, sku) for sku in sorted(ledger.items)}


def on_hand_by_location(ledger: Ledger) -> dict[str, int]:
    return {code: units_in_bin(ledger.moves, code) for code in sorted(ledger.bins)}


def total_units(ledger: Ledger) -> int:
    return sum(on_hand_by_sku(ledger).values())


def out_of_stock(ledger: Ledger) -> list[Item]:
    """Items with nothing on hand, in name order."""
    levels = on_hand_by_sku(ledger)
    return sorted(
        (i for i in ledger.items.values() if levels[i.sku] <= 0), key=lambda i: i.name
    )


def items_to_reorder(ledger: Ledger) -> list[Item]:
    """Items at or below their reorder point, the emptiest first."""
    levels = on_hand_by_sku(ledger)
    low = [i for i in ledger.items.values() if needs_reorder(i, levels[i.sku])]
    return sorted(low, key=lambda i: (levels[i.sku] - reorder_point(i), i.name))


def reorder_plan(ledger: Ledger) -> list[tuple[Item, int]]:
    """Items to reorder with the units to order, the emptiest first."""
    levels = on_hand_by_sku(ledger)
    return [(i, order_quantity(i, levels[i.sku])) for i in items_to_reorder(ledger)]


def bin_fill(ledger: Ledger) -> dict[str, float]:
    """How full each bin is, as a fraction of its capacity."""
    used = on_hand_by_location(ledger)
    return {
        code: used[code] / b.capacity if b.capacity else 0.0
        for code, b in sorted(ledger.bins.items())
    }


def fullest_bin(ledger: Ledger) -> Bin | None:
    fill = bin_fill(ledger)
    if not fill:
        return None
    code = max(sorted(fill), key=lambda c: fill[c])
    return ledger.bins[code]


def empty_bins(ledger: Ledger) -> list[Bin]:
    used = on_hand_by_location(ledger)
    return [b for code, b in sorted(ledger.bins.items()) if used[code] <= 0]


def space_left(ledger: Ledger) -> dict[str, int]:
    """Units each bin can still take."""
    used = on_hand_by_location(ledger)
    return {
        code: room_left(used[code], b.capacity)
        for code, b in sorted(ledger.bins.items())
    }


def bins_in_zone(ledger: Ledger, zone: str) -> list[Bin]:
    return [b for _, b in sorted(ledger.bins.items()) if b.zone == zone]


def zone_units(ledger: Ledger) -> dict[str, int]:
    """Units on hand per zone of the warehouse."""
    used = on_hand_by_location(ledger)
    totals: Counter[str] = Counter()
    for code, b in ledger.bins.items():
        totals[b.zone] += used[code]
    return dict(sorted(totals.items()))


def items_in_location(ledger: Ledger, location: str) -> dict[str, int]:
    """Units per item in one bin, leaving out items that are not there."""
    found = {sku: on_hand(ledger.moves, sku, location) for sku in sorted(ledger.items)}
    return {sku: units for sku, units in found.items() if units > 0}


# ------------------------------------------------------------------ value


def stock_value(ledger: Ledger) -> int:
    """What the stock on hand cost, in cents."""
    levels = on_hand_by_sku(ledger)
    return sum(levels[sku] * item.unit_cost_cents for sku, item in ledger.items.items())


def value_by_category(ledger: Ledger) -> dict[str, int]:
    """Cents of stock on hand per category, leaving out empty categories."""
    levels = on_hand_by_sku(ledger)
    totals: Counter[str] = Counter()
    for sku, item in ledger.items.items():
        totals[item.category] += levels[sku] * item.unit_cost_cents
    return {c: cents for c, cents in sorted(totals.items()) if cents}


def value_by_sku(ledger: Ledger) -> dict[str, int]:
    levels = on_hand_by_sku(ledger)
    return {
        sku: levels[sku] * ledger.items[sku].unit_cost_cents
        for sku in sorted(ledger.items)
        if levels[sku] > 0
    }


def dearest_stock(ledger: Ledger, limit: int = 5) -> list[tuple[Item, int]]:
    """Items holding the most value first; ties go to the name that sorts first."""
    values = value_by_sku(ledger)
    ranked = sorted(
        ((ledger.items[s], cents) for s, cents in values.items()),
        key=lambda pair: (-pair[1], pair[0].name),
    )
    return ranked[:limit]


def average_unit_cost(ledger: Ledger) -> float:
    """Mean unit cost in cents over the items; 0.0 for an empty ledger."""
    if not ledger.items:
        return 0.0
    return sum(i.unit_cost_cents for i in ledger.items.values()) / len(ledger.items)


def value_share_by_category(ledger: Ledger) -> dict[str, float]:
    values = value_by_category(ledger)
    total = sum(values.values())
    return {c: cents / total for c, cents in values.items()} if total else {}


def turnover(ledger: Ledger, moves: Sequence[Movement]) -> float:
    """Units shipped over units on hand now; 0.0 when nothing is on hand."""
    held = total_units(ledger)
    shipped = sum(move.quantity for move in shipments(moves))
    return shipped / held if held > 0 else 0.0


# ------------------------------------------------------------------ counts


def latest_counts(ledger: Ledger) -> dict[tuple[str, str], Count]:
    """The newest count of each item in each bin."""
    latest: dict[tuple[str, str], Count] = {}
    for count in sorted(ledger.counts, key=lambda c: c.counted_on):
        latest[(count.sku, count.location)] = count
    return latest


def shortfall_by_sku(ledger: Ledger) -> dict[str, int]:
    """Missing units per item over every count, leaving out items with none."""
    totals: Counter[str] = Counter()
    for count in ledger.counts:
        totals[count.sku] += shortfall(count.expected, count.counted)
    return {sku: units for sku, units in sorted(totals.items()) if units}


def writeoffs_by_sku(ledger: Ledger) -> dict[str, int]:
    """Cents written off per item, leaving out items with nothing written off."""
    written: Counter[str] = Counter()
    for count in ledger.counts:
        item = ledger.items[count.sku]
        written[item.sku] += writeoff_cents(item, count.expected, count.counted)
    return {sku: cents for sku, cents in sorted(written.items()) if cents}


def total_writeoffs(ledger: Ledger) -> int:
    return sum(writeoffs_by_sku(ledger).values())


def items_written_off(ledger: Ledger) -> list[tuple[Item, int]]:
    """Items with a write-off, the biggest first."""
    written = writeoffs_by_sku(ledger)
    pairs = [(ledger.items[s], cents) for s, cents in written.items()]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0].name))


def biggest_writeoff(ledger: Ledger) -> tuple[Item, int] | None:
    written = items_written_off(ledger)
    return written[0] if written else None


def writeoffs_by_category(ledger: Ledger) -> dict[str, int]:
    """Write-offs in cents by item category."""
    totals: Counter[str] = Counter()
    for item, cents in items_written_off(ledger):
        totals[item.category] += cents
    return dict(sorted(totals.items()))


def average_writeoff(ledger: Ledger) -> float:
    written = writeoffs_by_sku(ledger)
    return sum(written.values()) / len(written) if written else 0.0


def counts_with_surplus(ledger: Ledger) -> list[Count]:
    return [c for c in ledger.counts if c.counted > c.expected]


def count_accuracy(ledger: Ledger) -> float:
    """The share of counts that matched the ledger exactly; 1.0 with no counts."""
    if not ledger.counts:
        return 1.0
    exact = sum(1 for c in ledger.counts if c.counted == c.expected)
    return exact / len(ledger.counts)


# ------------------------------------------------------------------ posting


def posting_delay(move: Movement) -> int | None:
    """Days from the movement to its posting, or None while it is unposted."""
    if move.posted is None:
        return None
    return days_between(move.moved, move.posted)


def average_posting_delay(moves: Iterable[Movement]) -> float:
    """Mean days to post over posted movements; 0.0 when none are posted."""
    delays = [days_between(move.moved, move.posted) for move in moves if move.posted]
    return sum(delays) / len(delays) if delays else 0.0


def median_posting_delay(moves: Iterable[Movement]) -> float:
    """Median days to post over posted movements; 0.0 when none are posted."""
    delays = sorted(
        days_between(move.moved, move.posted) for move in moves if move.posted
    )
    if not delays:
        return 0.0
    middle = len(delays) // 2
    if len(delays) % 2:
        return float(delays[middle])
    return (delays[middle - 1] + delays[middle]) / 2


def slowest_posts(moves: Iterable[Movement], limit: int = 5) -> list[Movement]:
    """The movements that took longest to post, worst first."""
    late = late_posted_moves(moves)
    ranked = sorted(
        late,
        key=lambda x: (-days_between(x.moved, x.posted or x.moved), x.move_id),
    )
    return ranked[:limit]


def oldest_unposted(moves: Iterable[Movement]) -> Movement | None:
    """The unposted movement that has been waiting the longest."""
    waiting = unposted_moves(moves)
    if not waiting:
        return None
    return min(waiting, key=lambda move: (move.moved, move.move_id))


def delay_label(days: int) -> str:
    """The bucket a movement that took this many days to post belongs to."""
    if days <= 0:
        return "same day"
    if days <= 2:
        return "1-2"
    if days <= 7:
        return "3-7"
    return "8+"


def posting_delay_buckets(moves: Iterable[Movement]) -> dict[str, int]:
    """Posted movements by days to post: same day, 1-2, 3-7, 8+ days."""
    buckets = {"same day": 0, "1-2": 0, "3-7": 0, "8+": 0}
    for move in posted_moves(moves):
        days = days_between(move.moved, move.posted or move.moved)
        label = delay_label(days)
        buckets[label] += 1
    return buckets


def days_waiting_total(moves: Iterable[Movement], today: date) -> int:
    return sum(days_between(move.moved, today) for move in unposted_moves(moves))


def late_post_share(moves: Sequence[Movement]) -> float:
    """The share of all movements that were posted late; 0.0 for none."""
    return late_post_count(moves) / len(moves) if moves else 0.0


def posted_by_location(moves: Iterable[Movement]) -> dict[str, int]:
    counts: Counter[str] = Counter(move.location for move in posted_moves(moves))
    return dict(sorted(counts.items()))


def unposted_by_sku(moves: Iterable[Movement]) -> dict[str, int]:
    counts: Counter[str] = Counter(move.sku for move in unposted_moves(moves))
    return dict(sorted(counts.items()))


# ------------------------------------------------------------------ reports


def render_throughput(moves: Sequence[Movement]) -> str:
    months = monthly_throughput(moves)
    if not months:
        return "no movements"
    return "\n".join(f"{key}  {count}" for key, count in months.items())


def render_movers(ledger: Ledger, moves: Sequence[Movement], limit: int = 5) -> str:
    ranked = most_moved(ledger, moves, limit)
    if not ranked:
        return "no movements"
    return "\n".join(f"{n:>3}  {item.name}" for item, n in ranked)


def render_waiting(ledger: Ledger, today: date) -> str:
    waiting = waiting_too_long(ledger.moves, today)
    if not waiting:
        return "nothing waiting"
    lines = []
    for move in waiting:
        item = ledger.items[move.sku]
        age = days_between(move.moved, today)
        value = format_money(move.quantity * item.unit_cost_cents)
        lines.append(f"{item.name}  {move.kind}  {age} days  {value}")
    return "\n".join(lines)


def render_summary(ledger: Ledger, today: date) -> str:
    moves = ledger.moves
    rows = [
        ("items", str(len(ledger.items))),
        ("bins", str(len(ledger.bins))),
        ("movements", str(len(moves))),
        ("unposted", str(unposted_count(moves))),
        ("waiting", str(len(waiting_too_long(moves, today)))),
        ("on hand", str(total_units(ledger))),
        ("to order", str(len(items_to_reorder(ledger)))),
        ("empty", str(len(out_of_stock(ledger)))),
        ("counts", str(len(ledger.counts))),
        ("written", format_money(total_writeoffs(ledger))),
        ("value", format_money(stock_value(ledger))),
    ]
    return "\n".join(f"{label:<10}{value}" for label, value in rows)


def render_writeoffs(ledger: Ledger) -> str:
    rows = items_written_off(ledger)
    if not rows:
        return "no write-offs"
    return "\n".join(f"{item.name}  {format_money(cents)}" for item, cents in rows)


def render_categories(ledger: Ledger, moves: Sequence[Movement]) -> str:
    counts = category_counts(ledger, moves)
    if not counts:
        return "no movements"
    return "\n".join(f"{category}  {n}" for category, n in counts.items())


def render_reorder(ledger: Ledger) -> str:
    plan = reorder_plan(ledger)
    if not plan:
        return "nothing to reorder"
    return "\n".join(f"{item.name}  order {units}" for item, units in plan)


def render_value(ledger: Ledger) -> str:
    values = value_by_category(ledger)
    if not values:
        return "no stock"
    lines = [f"{category}  {format_money(cents)}" for category, cents in values.items()]
    lines.append(f"total  {format_money(stock_value(ledger))}")
    return "\n".join(lines)
