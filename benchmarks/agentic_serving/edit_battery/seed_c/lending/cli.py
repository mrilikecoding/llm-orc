"""Command line interface: ``python -m lending.cli <command>``."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from datetime import date

from . import catalog, circulation, stats
from .dates import format_date, parse_date
from .errors import LendingError
from .fines import loan_fine
from .inventory import open_loan_for_book
from .models import Book, Library, Member
from .money import format_fine, to_cents
from .output.export import write_catalog_csv
from .output.render import render_book, render_fines, render_loans
from .storage.library import LibraryStore

DEFAULT_STORE = "library.json"
REPORT_KINDS = ["summary", "circulation", "popular", "genres", "holds", "owing"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lending")
    parser.add_argument(
        "--store",
        default=os.environ.get("LENDING_STORE", DEFAULT_STORE),
        help="library file (default: $LENDING_STORE or library.json)",
    )
    parser.add_argument("--today", help="pretend today is this date (YYYY-MM-DD)")
    sub = parser.add_subparsers(dest="command", required=True)

    add_book = sub.add_parser("add-book", help="add a book to the catalog")
    add_book.add_argument("book_id")
    add_book.add_argument("title")
    add_book.add_argument("--author", required=True)
    add_book.add_argument("--genre", default="general")
    add_book.add_argument("--year", type=int, required=True)
    add_book.add_argument("--price", default="0")
    add_book.add_argument("--tag", action="append", default=[])

    add_member = sub.add_parser("add-member", help="register a member")
    add_member.add_argument("member_id")
    add_member.add_argument("name")
    add_member.add_argument("--kind", default="adult")

    checkout = sub.add_parser("checkout", help="lend a book")
    checkout.add_argument("book_id")
    checkout.add_argument("member_id")

    giveback = sub.add_parser("return", help="take a book back")
    giveback.add_argument("book_id")

    renew = sub.add_parser("renew", help="extend a loan")
    renew.add_argument("book_id")

    hold = sub.add_parser("hold", help="place a hold on a book")
    hold.add_argument("book_id")
    hold.add_argument("member_id")

    loans = sub.add_parser("loans", help="list books that are out")
    loans.add_argument("--member")
    loans.add_argument("--overdue", action="store_true")

    sub.add_parser("overdue", help="list overdue loans with fines")
    sub.add_parser("fines", help="list what each member owes")

    search = sub.add_parser("search", help="find books")
    search.add_argument("text")
    search.add_argument("--available", action="store_true")

    report = sub.add_parser("report", help="print a report")
    report.add_argument("kind", choices=REPORT_KINDS)

    export = sub.add_parser("export", help="write the catalog to a CSV file")
    export.add_argument("path")
    return parser


def _today(args: argparse.Namespace) -> date:
    return parse_date(args.today) if args.today else date.today()


def _cmd_add_book(
    args: argparse.Namespace, library: Library, store: LibraryStore
) -> int:
    book = Book(
        book_id=args.book_id,
        title=args.title,
        author=args.author,
        genre=args.genre,
        year=args.year,
        price_cents=to_cents(args.price),
        tags=list(args.tag),
    )
    store.add_book(library, book)
    store.save(library)
    print(f"added {render_book(book)}")
    return 0


def _cmd_add_member(
    args: argparse.Namespace, library: Library, store: LibraryStore
) -> int:
    member = Member(
        member_id=args.member_id,
        name=args.name,
        kind=args.kind,
        joined=_today(args),
    )
    store.add_member(library, member)
    store.save(library)
    print(f"registered {member.name} ({member.kind})")
    return 0


def _cmd_checkout(
    args: argparse.Namespace, library: Library, store: LibraryStore
) -> int:
    loan = circulation.checkout(library, args.book_id, args.member_id, _today(args))
    store.save(library)
    title = library.books[loan.book_id].title
    name = library.members[loan.member_id].name
    print(f"{name} borrowed {title}, due {format_date(loan.due)}")
    return 0


def _cmd_return(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    today = _today(args)
    loan = circulation.return_book(library, args.book_id, today)
    store.save(library)
    title = library.books[loan.book_id].title
    fine = loan_fine(loan, library.members[loan.member_id], today)
    suffix = f", fine {format_fine(fine)}" if fine else ""
    print(f"returned {title}{suffix}")
    return 0


def _cmd_renew(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    loan = circulation.renew(library, args.book_id)
    store.save(library)
    title = library.books[loan.book_id].title
    print(f"renewed {title}, now due {format_date(loan.due)}")
    return 0


def _cmd_hold(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    circulation.place_hold(library, args.book_id, args.member_id, _today(args))
    store.save(library)
    place = len(circulation.hold_queue(library, args.book_id))
    print(f"hold placed, {place} in the queue")
    return 0


def _cmd_loans(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    today = _today(args)
    loans = stats.open_loans(library.loans)
    if args.member:
        loans = stats.loans_for_member(loans, args.member)
    if args.overdue:
        loans = stats.overdue_loans(loans, today)
    print(render_loans(library, loans))
    return 0


def _cmd_overdue(
    args: argparse.Namespace, library: Library, store: LibraryStore
) -> int:
    print(stats.render_overdue(library, _today(args)))
    return 0


def _cmd_fines(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    print(render_fines(library, _today(args)))
    return 0


def _cmd_search(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    if args.available:
        found = catalog.search_available(library, args.text)
    else:
        found = catalog.search(library.books.values(), args.text)
    for book in found:
        on_loan = open_loan_for_book(library.loans, book.book_id) is not None
        print(render_book(book) + ("  [on loan]" if on_loan else ""))
    return 0


def _cmd_report(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    today = _today(args)
    renderers = {
        "summary": lambda: stats.render_summary(library, today),
        "circulation": lambda: stats.render_circulation(library.loans),
        "popular": lambda: stats.render_popular(library, library.loans),
        "genres": lambda: stats.render_genres(library, library.loans),
        "holds": lambda: stats.render_holds(library),
        "owing": lambda: stats.render_owing(library, today),
    }
    print(renderers[args.kind]())
    return 0


def _cmd_export(args: argparse.Namespace, library: Library, store: LibraryStore) -> int:
    count = write_catalog_csv(
        args.path, catalog.sorted_by_title(library.books.values())
    )
    print(f"wrote {count} books to {args.path}")
    return 0


COMMANDS = {
    "add-book": _cmd_add_book,
    "add-member": _cmd_add_member,
    "checkout": _cmd_checkout,
    "return": _cmd_return,
    "renew": _cmd_renew,
    "hold": _cmd_hold,
    "loans": _cmd_loans,
    "overdue": _cmd_overdue,
    "fines": _cmd_fines,
    "search": _cmd_search,
    "report": _cmd_report,
    "export": _cmd_export,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = LibraryStore(args.store)
    library = store.load()
    try:
        return COMMANDS[args.command](args, library, store)
    except (LendingError, KeyError, ValueError) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
