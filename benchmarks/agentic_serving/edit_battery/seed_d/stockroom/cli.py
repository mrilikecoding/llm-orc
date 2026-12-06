"""Command line interface: ``python -m stockroom.cli <command>``."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from datetime import date

from . import analytics, catalog, movements
from .counts import describe_count
from .dates import format_date, parse_date
from .errors import StockError
from .models import Bin, Item, Ledger
from .money import format_money, to_cents
from .movements import on_hand
from .output.export import write_items_csv
from .output.render import (
    render_daily_report,
    render_item,
    render_move_line,
    render_stock,
    render_writeoff_table,
)
from .policy import default_capacity
from .storage.ledger import LedgerStore

DEFAULT_STORE = "ledger.json"
REPORT_KINDS = [
    "summary",
    "throughput",
    "movers",
    "categories",
    "value",
    "reorder",
    "writeoffs",
    "daily",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stockroom")
    parser.add_argument(
        "--store",
        default=os.environ.get("STOCKROOM_STORE", DEFAULT_STORE),
        help="ledger file (default: $STOCKROOM_STORE or ledger.json)",
    )
    parser.add_argument("--today", help="pretend today is this date (YYYY-MM-DD)")
    sub = parser.add_subparsers(dest="command", required=True)

    add_item = sub.add_parser("add-item", help="add an item to the catalog")
    add_item.add_argument("sku")
    add_item.add_argument("name")
    add_item.add_argument("--category", default="standard")
    add_item.add_argument("--cost", default="0")
    add_item.add_argument("--reorder-level", type=int, default=0)
    add_item.add_argument("--tag", action="append", default=[])

    add_bin = sub.add_parser("add-bin", help="add a bin to the warehouse")
    add_bin.add_argument("code")
    add_bin.add_argument("--zone", default="A")
    add_bin.add_argument("--capacity", type=int)

    receive = sub.add_parser("receive", help="put a lot into a bin")
    receive.add_argument("sku")
    receive.add_argument("quantity", type=int)
    receive.add_argument("location")

    ship = sub.add_parser("ship", help="take units out of a bin")
    ship.add_argument("sku")
    ship.add_argument("quantity", type=int)
    ship.add_argument("location")

    adjust = sub.add_parser("adjust", help="correct a bin by a signed number")
    adjust.add_argument("sku")
    adjust.add_argument("delta", type=int)
    adjust.add_argument("location")

    post = sub.add_parser("post", help="post a movement to the books")
    post.add_argument("move_id", type=int)

    count = sub.add_parser("count", help="record a stock count")
    count.add_argument("sku")
    count.add_argument("location")
    count.add_argument("counted", type=int)

    stock = sub.add_parser("stock", help="list the items that are in stock")
    stock.add_argument("--location")
    stock.add_argument("--low", action="store_true")

    moves = sub.add_parser("moves", help="list movements, newest first")
    moves.add_argument("--sku")
    moves.add_argument("--unposted", action="store_true")

    sub.add_parser("writeoffs", help="list what was written off")

    search = sub.add_parser("search", help="find items")
    search.add_argument("text")
    search.add_argument("--stocked", action="store_true")

    report = sub.add_parser("report", help="print a report")
    report.add_argument("kind", choices=REPORT_KINDS)

    export = sub.add_parser("export", help="write the items to a CSV file")
    export.add_argument("path")
    return parser


def _today(args: argparse.Namespace) -> date:
    return parse_date(args.today) if args.today else date.today()


def _cmd_add_item(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    item = Item(
        sku=args.sku,
        name=args.name,
        category=args.category,
        unit_cost_cents=to_cents(args.cost),
        reorder_level=args.reorder_level,
        tags=list(args.tag),
    )
    store.add_item(ledger, item)
    store.save(ledger)
    print(f"added {render_item(item)}")
    return 0


def _cmd_add_bin(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    capacity = args.capacity if args.capacity is not None else default_capacity()
    store.add_bin(ledger, Bin(args.code, args.zone, capacity))
    store.save(ledger)
    print(f"added bin {args.code} in zone {args.zone}, up to {capacity} units")
    return 0


def _cmd_receive(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    move = movements.receive(
        ledger, args.sku, args.quantity, args.location, _today(args)
    )
    store.save(ledger)
    name = ledger.items[move.sku].name
    print(f"received {move.quantity} {name} into {move.location}")
    return 0


def _cmd_ship(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    move = movements.ship(ledger, args.sku, args.quantity, args.location, _today(args))
    store.save(ledger)
    name = ledger.items[move.sku].name
    value = format_money(move.quantity * ledger.items[move.sku].unit_cost_cents)
    print(f"shipped {move.quantity} {name} from {move.location}, worth {value}")
    return 0


def _cmd_adjust(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    move = movements.adjust(ledger, args.sku, args.delta, args.location, _today(args))
    store.save(ledger)
    name = ledger.items[move.sku].name
    print(f"adjusted {name} in {move.location} by {move.quantity:+d}")
    return 0


def _cmd_post(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    move = movements.post_movement(ledger, args.move_id, _today(args))
    store.save(ledger)
    print(f"posted movement {move.move_id} on {format_date(_today(args))}")
    return 0


def _cmd_count(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    count = movements.record_count(
        ledger, args.sku, args.location, args.counted, _today(args)
    )
    store.save(ledger)
    print(describe_count(ledger.items[count.sku], count.expected, count.counted))
    return 0


def _stock_items(args: argparse.Namespace, ledger: Ledger) -> list[Item]:
    items = catalog.stocked_items(ledger)
    if args.location:
        items = catalog.items_in_bin(ledger, args.location)
    if args.low:
        low = {i.sku for i in catalog.low_stock_items(ledger)}
        items = [i for i in items if i.sku in low]
    return items


def _cmd_stock(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    items = _stock_items(args, ledger)
    print(render_stock(ledger, items, args.location))
    return 0


def _cmd_moves(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    found = list(ledger.moves)
    if args.sku:
        found = analytics.moves_for_sku(found, args.sku)
    if args.unposted:
        found = analytics.unposted_moves(found)
    for move in sorted(found, key=lambda m: (m.moved, m.move_id), reverse=True):
        print(render_move_line(ledger, move))
    return 0


def _cmd_writeoffs(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    print(render_writeoff_table(ledger))
    return 0


def _cmd_search(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    if args.stocked:
        found = catalog.search_stocked(ledger, args.text)
    else:
        found = catalog.search(ledger.items.values(), args.text)
    for item in found:
        units = on_hand(ledger.moves, item.sku)
        print(render_item(item) + f"  [{units} on hand]")
    return 0


def _cmd_report(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    today = _today(args)
    renderers = {
        "summary": lambda: analytics.render_summary(ledger, today),
        "throughput": lambda: analytics.render_throughput(ledger.moves),
        "movers": lambda: analytics.render_movers(ledger, ledger.moves),
        "categories": lambda: analytics.render_categories(ledger, ledger.moves),
        "value": lambda: analytics.render_value(ledger),
        "reorder": lambda: analytics.render_reorder(ledger),
        "writeoffs": lambda: analytics.render_writeoffs(ledger),
        "daily": lambda: render_daily_report(ledger, today),
    }
    print(renderers[args.kind]())
    return 0


def _cmd_export(args: argparse.Namespace, ledger: Ledger, store: LedgerStore) -> int:
    count = write_items_csv(args.path, catalog.sorted_by_name(ledger.items.values()))
    print(f"wrote {count} items to {args.path}")
    return 0


COMMANDS = {
    "add-item": _cmd_add_item,
    "add-bin": _cmd_add_bin,
    "receive": _cmd_receive,
    "ship": _cmd_ship,
    "adjust": _cmd_adjust,
    "post": _cmd_post,
    "count": _cmd_count,
    "stock": _cmd_stock,
    "moves": _cmd_moves,
    "writeoffs": _cmd_writeoffs,
    "search": _cmd_search,
    "report": _cmd_report,
    "export": _cmd_export,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = LedgerStore(args.store)
    ledger = store.load()
    try:
        return COMMANDS[args.command](args, ledger, store)
    except (StockError, KeyError, ValueError) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
