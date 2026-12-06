"""Text for people: items, bins, stock levels, movements and write-offs."""

from __future__ import annotations

from datetime import date

from ..analytics import (
    items_to_reorder,
    items_written_off,
    on_hand_by_sku,
    out_of_stock,
    stock_value,
    total_writeoffs,
    unposted_moves,
    waiting_too_long,
)
from ..dates import format_date
from ..models import Bin, Item, Ledger, Movement
from ..money import format_money
from ..movements import on_hand
from ..reorder import reorder_point
from ..zones import zone_fill
from .table import render_table


def render_item(item: Item) -> str:
    return f"{item.sku}  {item.name} ({item.category})"


def render_bin(bin_: Bin) -> str:
    return f"{bin_.code}  zone {bin_.zone}, holds up to {bin_.capacity}"


def render_move_line(ledger: Ledger, move: Movement) -> str:
    name = ledger.items[move.sku].name
    state = "posted" if move.is_posted else "unposted"
    return f"{format_date(move.moved)} {move.kind} {move.quantity} {name} ({state})"


def render_stock(ledger: Ledger, items: list[Item], location: str | None) -> str:
    """One row per item with the units on hand (in one bin, or in all of them)."""
    rows = [
        [item.sku, item.name, str(on_hand(ledger.moves, item.sku, location))]
        for item in items
    ]
    return render_table(["sku", "name", "on hand"], rows)


def render_writeoff_table(ledger: Ledger) -> str:
    """One line per item with a write-off, biggest first."""
    rows = [
        [item.name, format_money(cents)] for item, cents in items_written_off(ledger)
    ]
    return render_table(["item", "written off"], rows)


def render_daily_report(ledger: Ledger, today: date) -> str:
    """Everything a supervisor wants at the start of the day, in sections."""
    lines = [f"Stock report for {format_date(today)}", ""]
    levels = on_hand_by_sku(ledger)
    lines.append("Value")
    lines.append(f"  on hand  {format_money(stock_value(ledger))}")
    lines.append(f"  written off  {format_money(total_writeoffs(ledger))}")
    lines.append("")
    low = items_to_reorder(ledger)
    lines.append(f"Reorder ({len(low)})")
    for item in low:
        point = reorder_point(item)
        lines.append(f"  {item.name}: {levels[item.sku]} on hand, point {point}")
    if not low:
        lines.append("  nothing to reorder")
    lines.append("")
    empty = out_of_stock(ledger)
    lines.append(f"Out of stock ({len(empty)})")
    for item in empty:
        cost = format_money(item.unit_cost_cents)
        lines.append(f"  {item.name} at {cost} a unit")
    if not empty:
        lines.append("  everything is in stock")
    lines.append("")
    waiting = waiting_too_long(ledger.moves, today)
    pending = unposted_moves(ledger.moves)
    lines.append(f"Waiting to be posted ({len(waiting)} of {len(pending)})")
    for move in waiting:
        lines.append("  " + render_move_line(ledger, move))
    if not waiting:
        lines.append("  nothing is late")
    lines.append("")
    lines.append("Zones")
    for zone, (used, room) in zone_fill(ledger).items():
        lines.append(f"  {zone}: {used} of {room} units")
    written = items_written_off(ledger)
    if written:
        lines.append("")
        lines.append("Write-offs")
        for item, cents in written:
            lines.append(f"  {item.name}  {format_money(cents)}")
    return "\n".join(lines)
