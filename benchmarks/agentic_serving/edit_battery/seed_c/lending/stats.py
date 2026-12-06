"""Loan statistics: selections, counts, durations, lateness, fines and holds.

Every function is pure. Loan lists come first, then the library when books or
members are needed, then today's date when the answer depends on it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import date

from .dates import add_days, days_between, month_key, month_range, quarter_key, year_key
from .fines import days_late, loan_fine
from .models import Book, Library, Loan, Member
from .money import format_fine

# ------------------------------------------------------------------ selections


def open_loans(loans: Iterable[Loan]) -> list[Loan]:
    """Loans whose book has not come back."""
    return [loan for loan in loans if loan.is_open]


def returned_loans(loans: Iterable[Loan]) -> list[Loan]:
    """Loans whose book has come back."""
    return [loan for loan in loans if not loan.is_open]


def loans_for_member(loans: Iterable[Loan], member_id: str) -> list[Loan]:
    return [loan for loan in loans if loan.member_id == member_id]


def loans_for_book(loans: Iterable[Loan], book_id: str) -> list[Loan]:
    return [loan for loan in loans if loan.book_id == book_id]


def loans_borrowed_between(loans: Iterable[Loan], start: date, end: date) -> list[Loan]:
    """Loans borrowed on or after ``start`` and on or before ``end``."""
    return [loan for loan in loans if start <= loan.borrowed <= end]


def open_count(loans: Iterable[Loan]) -> int:
    return len(open_loans(loans))


def returned_count(loans: Iterable[Loan]) -> int:
    return len(returned_loans(loans))


def late_returned_loans(loans: Iterable[Loan]) -> list[Loan]:
    """Returned loans that came back after their due date."""
    return [
        loan for loan in loans if loan.returned is not None and loan.returned > loan.due
    ]


def late_count(loans: Iterable[Loan]) -> int:
    return len(late_returned_loans(loans))


def overdue_loans(loans: Iterable[Loan], today: date) -> list[Loan]:
    """Open loans past their due date, the longest overdue first."""
    late = [loan for loan in open_loans(loans) if today > loan.due]
    return sorted(late, key=lambda loan: (loan.due, loan.loan_id))


def overdue_count(loans: Iterable[Loan], today: date) -> int:
    return len(overdue_loans(loans, today))


def due_soon(loans: Iterable[Loan], today: date, days: int = 3) -> list[Loan]:
    """Open loans due from today up to ``days`` days ahead, soonest first."""
    horizon = add_days(today, days)
    soon = [loan for loan in open_loans(loans) if today <= loan.due <= horizon]
    return sorted(soon, key=lambda loan: (loan.due, loan.loan_id))


def due_on(loans: Iterable[Loan], day: date) -> list[Loan]:
    return [loan for loan in open_loans(loans) if loan.due == day]


def renewed_loans(loans: Iterable[Loan]) -> list[Loan]:
    return [loan for loan in loans if loan.renewals > 0]


# ------------------------------------------------------------------ circulation


def _count_by(loans: Iterable[Loan], key: Callable[[Loan], str]) -> dict[str, int]:
    counts: Counter[str] = Counter(key(loan) for loan in loans)
    return dict(sorted(counts.items()))


def monthly_circulation(loans: Iterable[Loan]) -> dict[str, int]:
    """Loans per month, by the month the book was borrowed."""
    return _count_by(loans, lambda loan: month_key(loan.borrowed))


def quarterly_circulation(loans: Iterable[Loan]) -> dict[str, int]:
    return _count_by(loans, lambda loan: quarter_key(loan.borrowed))


def yearly_circulation(loans: Iterable[Loan]) -> dict[str, int]:
    return _count_by(loans, lambda loan: year_key(loan.borrowed))


def weekday_circulation(loans: Iterable[Loan]) -> dict[str, int]:
    """Loans by the weekday they were borrowed, Monday first."""
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    counts = Counter(names[loan.borrowed.weekday()] for loan in loans)
    return {name: counts[name] for name in names if counts[name]}


def busiest_month(loans: Iterable[Loan]) -> str | None:
    """The month with the most loans; the earliest wins a tie."""
    months = monthly_circulation(loans)
    if not months:
        return None
    return max(months, key=lambda key: (months[key], -int(key.replace("-", ""))))


def quietest_month(loans: Iterable[Loan]) -> str | None:
    months = monthly_circulation(loans)
    if not months:
        return None
    return min(months, key=lambda key: (months[key], int(key.replace("-", ""))))


def busiest_weekday(loans: Iterable[Loan]) -> str | None:
    days = weekday_circulation(loans)
    if not days:
        return None
    return max(days, key=lambda name: days[name])


def month_over_month(loans: Iterable[Loan]) -> dict[str, int]:
    """Change in loans from each month to the next, keyed by the later month."""
    months = monthly_circulation(loans)
    keys = list(months)
    return {b: months[b] - months[a] for a, b in zip(keys, keys[1:], strict=False)}


def circulation_filled(loans: Sequence[Loan], start: date, end: date) -> dict[str, int]:
    """Monthly loans for every month from start to end, empty months as 0."""
    months = monthly_circulation(loans)
    return {key: months.get(key, 0) for key in month_range(start, end)}


def circulation_total(loans: Iterable[Loan]) -> int:
    return sum(monthly_circulation(loans).values())


def average_monthly_circulation(loans: Sequence[Loan]) -> float:
    months = monthly_circulation(loans)
    return sum(months.values()) / len(months) if months else 0.0


# ------------------------------------------------------------------ books


def loan_counts_by_book(loans: Iterable[Loan]) -> Counter[str]:
    return Counter(loan.book_id for loan in loans)


def popular_books(
    library: Library, loans: Iterable[Loan], limit: int = 5
) -> list[tuple[Book, int]]:
    """Most borrowed books first; ties go to the title that sorts first."""
    counts = loan_counts_by_book(loans)
    ranked = sorted(
        ((library.books[b], n) for b, n in counts.items() if b in library.books),
        key=lambda pair: (-pair[1], pair[0].title),
    )
    return ranked[:limit]


def never_borrowed(library: Library, loans: Iterable[Loan]) -> list[Book]:
    seen = {loan.book_id for loan in loans}
    return sorted(
        (b for b in library.books.values() if b.book_id not in seen),
        key=lambda b: b.title,
    )


def genre_counts(library: Library, loans: Iterable[Loan]) -> dict[str, int]:
    """Loans per genre of the borrowed book."""
    counts: Counter[str] = Counter(
        library.books[loan.book_id].genre
        for loan in loans
        if loan.book_id in library.books
    )
    return dict(sorted(counts.items()))


def author_counts(library: Library, loans: Iterable[Loan]) -> dict[str, int]:
    counts: Counter[str] = Counter(
        library.books[loan.book_id].author
        for loan in loans
        if loan.book_id in library.books
    )
    return dict(sorted(counts.items()))


def popular_genre(library: Library, loans: Iterable[Loan]) -> str | None:
    counts = genre_counts(library, loans)
    if not counts:
        return None
    return max(sorted(counts), key=lambda genre: counts[genre])


def popular_author(library: Library, loans: Iterable[Loan]) -> str | None:
    counts = author_counts(library, loans)
    if not counts:
        return None
    return max(sorted(counts), key=lambda author: counts[author])


def idle_books(
    library: Library, loans: Sequence[Loan], today: date, days: int
) -> list[Book]:
    """Books not borrowed in the last ``days`` days (never borrowed counts)."""
    cutoff = add_days(today, -days)
    recent = {loan.book_id for loan in loans if loan.borrowed >= cutoff}
    return sorted(
        (b for b in library.books.values() if b.book_id not in recent),
        key=lambda b: b.title,
    )


def average_borrows_per_book(library: Library, loans: Sequence[Loan]) -> float:
    return len(loans) / len(library.books) if library.books else 0.0


def genre_share(library: Library, loans: Sequence[Loan]) -> dict[str, float]:
    """Each genre's share of all loans, as fractions that add up to 1."""
    counts = genre_counts(library, loans)
    total = sum(counts.values())
    return {genre: n / total for genre, n in counts.items()} if total else {}


# ------------------------------------------------------------------ members


def loan_counts_by_member(loans: Iterable[Loan]) -> Counter[str]:
    return Counter(loan.member_id for loan in loans)


def top_borrowers(
    library: Library, loans: Iterable[Loan], limit: int = 5
) -> list[tuple[Member, int]]:
    """Members with the most loans first; ties go to the name that sorts first."""
    counts = loan_counts_by_member(loans)
    ranked = sorted(
        ((library.members[m], n) for m, n in counts.items() if m in library.members),
        key=lambda pair: (-pair[1], pair[0].name),
    )
    return ranked[:limit]


def members_with_open_loans(library: Library) -> list[Member]:
    holders = {loan.member_id for loan in open_loans(library.loans)}
    return sorted(
        (m for m in library.members.values() if m.member_id in holders),
        key=lambda m: m.name,
    )


def members_without_loans(library: Library, loans: Iterable[Loan]) -> list[Member]:
    seen = {loan.member_id for loan in loans}
    return sorted(
        (m for m in library.members.values() if m.member_id not in seen),
        key=lambda m: m.name,
    )


def member_kind_counts(library: Library) -> dict[str, int]:
    counts: Counter[str] = Counter(m.kind for m in library.members.values())
    return dict(sorted(counts.items()))


def new_members(library: Library, month: str) -> list[Member]:
    """Members who joined in the given month ("2024-03")."""
    return sorted(
        (m for m in library.members.values() if month_key(m.joined) == month),
        key=lambda m: (m.joined, m.name),
    )


def inactive_members(library: Library) -> list[Member]:
    return sorted(
        (m for m in library.members.values() if not m.active), key=lambda m: m.name
    )


def average_loans_per_member(library: Library, loans: Sequence[Loan]) -> float:
    return len(loans) / len(library.members) if library.members else 0.0


def member_history(
    library: Library, loans: Iterable[Loan], member_id: str
) -> list[str]:
    """One line per loan of the member, oldest first."""
    mine = sorted(loans_for_member(loans, member_id), key=lambda x: x.borrowed)
    lines = []
    for loan in mine:
        title = (
            library.books[loan.book_id].title if loan.book_id in library.books else "?"
        )
        state = "out" if loan.is_open else f"back {loan.returned}"
        lines.append(f"{loan.borrowed} {title} ({state})")
    return lines


# ------------------------------------------------------------------ durations


def loan_days(loan: Loan, today: date) -> int:
    """Days the book was kept: until it came back, or until today if still out."""
    return days_between(loan.borrowed, loan.returned or today)


def average_loan_days(loans: Iterable[Loan]) -> float:
    """Mean days kept over returned loans; 0.0 when none have come back."""
    kept = [
        days_between(loan.borrowed, loan.returned) for loan in loans if loan.returned
    ]
    return sum(kept) / len(kept) if kept else 0.0


def longest_loans(loans: Iterable[Loan], today: date, limit: int = 5) -> list[Loan]:
    ranked = sorted(loans, key=lambda loan: (-loan_days(loan, today), loan.loan_id))
    return ranked[:limit]


def shortest_loans(loans: Iterable[Loan], limit: int = 5) -> list[Loan]:
    done = returned_loans(loans)
    ranked = sorted(
        done, key=lambda x: (days_between(x.borrowed, x.returned or x.due), x.loan_id)
    )
    return ranked[:limit]


def length_label(days: int) -> str:
    """The bucket a loan of this many days belongs to."""
    if days <= 7:
        return "1-7"
    if days <= 14:
        return "8-14"
    if days <= 21:
        return "15-21"
    return "22+"


def loan_length_buckets(loans: Iterable[Loan]) -> dict[str, int]:
    """Returned loans by how long the book was kept: 1-7, 8-14, 15-21, 22+ days."""
    buckets = {"1-7": 0, "8-14": 0, "15-21": 0, "22+": 0}
    for loan in returned_loans(loans):
        days = days_between(loan.borrowed, loan.returned or loan.borrowed)
        label = length_label(days)
        buckets[label] += 1
    return buckets


def renewal_counts(loans: Iterable[Loan]) -> dict[int, int]:
    """How many loans were renewed 0, 1, 2 ... times."""
    counts: Counter[int] = Counter(loan.renewals for loan in loans)
    return dict(sorted(counts.items()))


def average_renewals(loans: Sequence[Loan]) -> float:
    return sum(loan.renewals for loan in loans) / len(loans) if loans else 0.0


def renewal_rate(loans: Sequence[Loan]) -> float:
    """The share of loans renewed at least once."""
    return len(renewed_loans(loans)) / len(loans) if loans else 0.0


# ------------------------------------------------------------------ lateness


def days_late_total(loans: Iterable[Loan], today: date) -> int:
    return sum(days_late(loan, today) for loan in loans)


def average_days_late(loans: Iterable[Loan]) -> float:
    """Mean days past due over loans that came back late; 0.0 when none did."""
    late = late_returned_loans(loans)
    if not late:
        return 0.0
    return sum(
        days_between(loan.due, loan.returned or loan.due) for loan in late
    ) / len(late)


def latest_returns(loans: Iterable[Loan], limit: int = 5) -> list[Loan]:
    """The loans that came back latest past their due date, worst first."""
    late = late_returned_loans(loans)
    ranked = sorted(
        late,
        key=lambda x: (-days_between(x.due, x.returned or x.due), x.loan_id),
    )
    return ranked[:limit]


def late_by_member(library: Library, loans: Iterable[Loan]) -> dict[str, int]:
    """Late returns per member name."""
    counts: Counter[str] = Counter(
        library.members[loan.member_id].name
        for loan in late_returned_loans(loans)
        if loan.member_id in library.members
    )
    return dict(sorted(counts.items()))


# ------------------------------------------------------------------ fines


def fines_by_member(library: Library, today: date) -> dict[str, int]:
    """Fine in cents per member id, leaving out members who owe nothing."""
    owed: Counter[str] = Counter()
    for loan in library.loans:
        member = library.members[loan.member_id]
        owed[member.member_id] += loan_fine(loan, member, today)
    return {m: cents for m, cents in sorted(owed.items()) if cents}


def total_fines(library: Library, today: date) -> int:
    return sum(fines_by_member(library, today).values())


def members_owing(library: Library, today: date) -> list[tuple[Member, int]]:
    """Members who owe a fine, the biggest first."""
    owed = fines_by_member(library, today)
    pairs = [(library.members[m], cents) for m, cents in owed.items()]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0].name))


def biggest_fine(library: Library, today: date) -> tuple[Member, int] | None:
    owing = members_owing(library, today)
    return owing[0] if owing else None


def fines_by_kind(library: Library, today: date) -> dict[str, int]:
    """Fines in cents by member kind (adult, junior, senior)."""
    totals: Counter[str] = Counter()
    for member, cents in members_owing(library, today):
        totals[member.kind] += cents
    return dict(sorted(totals.items()))


def average_fine(library: Library, today: date) -> float:
    owed = fines_by_member(library, today)
    return sum(owed.values()) / len(owed) if owed else 0.0


# ------------------------------------------------------------------ holds


def hold_counts(library: Library) -> dict[str, int]:
    counts: Counter[str] = Counter(h.book_id for h in library.holds)
    return dict(sorted(counts.items()))


def books_with_holds(library: Library) -> list[Book]:
    return sorted(
        (library.books[b] for b in hold_counts(library) if b in library.books),
        key=lambda b: b.title,
    )


def longest_queue(library: Library) -> tuple[str, int] | None:
    counts = hold_counts(library)
    if not counts:
        return None
    book_id = max(sorted(counts), key=lambda b: counts[b])
    return book_id, counts[book_id]


def holds_for_member(library: Library, member_id: str) -> list[Book]:
    return [
        library.books[h.book_id]
        for h in sorted(library.holds, key=lambda h: h.placed)
        if h.member_id == member_id and h.book_id in library.books
    ]


def oldest_hold(library: Library) -> date | None:
    return min((h.placed for h in library.holds), default=None)


def average_hold_age(library: Library, today: date) -> float:
    """Mean days the holds have been waiting; 0.0 when there are none."""
    ages = [days_between(h.placed, today) for h in library.holds]
    return sum(ages) / len(ages) if ages else 0.0


# ------------------------------------------------------------------ collection


def utilization(library: Library) -> float:
    """The share of books that are out right now."""
    if not library.books:
        return 0.0
    out = {loan.book_id for loan in open_loans(library.loans)}
    return len(out & set(library.books)) / len(library.books)


def books_on_loan_count(library: Library) -> int:
    return len({loan.book_id for loan in open_loans(library.loans)})


def collection_value(library: Library) -> int:
    """What it would cost to replace every book, in cents."""
    return sum(book.price_cents for book in library.books.values())


def value_on_loan(library: Library) -> int:
    out = {loan.book_id for loan in open_loans(library.loans)}
    return sum(library.books[b].price_cents for b in out if b in library.books)


def genres_on_shelf(library: Library) -> list[str]:
    out = {loan.book_id for loan in open_loans(library.loans)}
    return sorted({b.genre for b in library.books.values() if b.book_id not in out})


# ------------------------------------------------------------------ more views


def loans_by_member_kind(library: Library, loans: Iterable[Loan]) -> dict[str, int]:
    """Loans per member kind (adult, junior, senior)."""
    counts: Counter[str] = Counter(
        library.members[loan.member_id].kind
        for loan in loans
        if loan.member_id in library.members
    )
    return dict(sorted(counts.items()))


def daily_circulation(loans: Iterable[Loan]) -> dict[date, int]:
    counts: Counter[date] = Counter(loan.borrowed for loan in loans)
    return dict(sorted(counts.items()))


def peak_day(loans: Iterable[Loan]) -> date | None:
    """The day with the most loans; the earliest wins a tie."""
    days = daily_circulation(loans)
    if not days:
        return None
    return max(days, key=lambda day: (days[day], -day.toordinal()))


def weekly_circulation(loans: Iterable[Loan]) -> dict[str, int]:
    """Loans per ISO week, keyed like "2024-W09"."""

    def week(loan: Loan) -> str:
        year, number, _ = loan.borrowed.isocalendar()
        return f"{year:04d}-W{number:02d}"

    return _count_by(loans, week)


def median_loan_days(loans: Iterable[Loan]) -> float:
    """Median days kept over returned loans; 0.0 when none have come back."""
    kept = sorted(
        days_between(loan.borrowed, loan.returned) for loan in loans if loan.returned
    )
    if not kept:
        return 0.0
    middle = len(kept) // 2
    if len(kept) % 2:
        return float(kept[middle])
    return (kept[middle - 1] + kept[middle]) / 2


def longest_out(loans: Iterable[Loan]) -> Loan | None:
    """The open loan that has been out the longest."""
    out = open_loans(loans)
    if not out:
        return None
    return min(out, key=lambda loan: (loan.borrowed, loan.loan_id))


def due_this_week(loans: Iterable[Loan], today: date) -> list[Loan]:
    return due_soon(loans, today, days=6)


def member_open_counts(library: Library) -> dict[str, int]:
    """Books out right now, by member name, for members who have any."""
    counts: Counter[str] = Counter(
        library.members[loan.member_id].name for loan in open_loans(library.loans)
    )
    return dict(sorted(counts.items()))


def overdue_by_member(library: Library, today: date) -> dict[str, int]:
    counts: Counter[str] = Counter(
        library.members[loan.member_id].name
        for loan in overdue_loans(library.loans, today)
    )
    return dict(sorted(counts.items()))


def books_per_genre(library: Library) -> dict[str, int]:
    counts: Counter[str] = Counter(b.genre for b in library.books.values())
    return dict(sorted(counts.items()))


def average_price(library: Library) -> float:
    """Mean replacement price in cents; 0.0 for an empty library."""
    if not library.books:
        return 0.0
    return collection_value(library) / len(library.books)


def dearest_on_loan(library: Library) -> Book | None:
    out = {loan.book_id for loan in open_loans(library.loans)}
    books = [library.books[b] for b in out if b in library.books]
    if not books:
        return None
    return max(books, key=lambda b: (b.price_cents, b.title))


def hold_wait_days(library: Library, book_id: str, today: date) -> list[int]:
    """Days each hold on the book has waited, oldest hold first."""
    holds = sorted(
        (h for h in library.holds if h.book_id == book_id), key=lambda h: h.placed
    )
    return [days_between(h.placed, today) for h in holds]


# ------------------------------------------------------------------ reports


def render_circulation(loans: Sequence[Loan]) -> str:
    months = monthly_circulation(loans)
    if not months:
        return "no loans"
    return "\n".join(f"{key}  {count}" for key, count in months.items())


def render_popular(library: Library, loans: Sequence[Loan], limit: int = 5) -> str:
    ranked = popular_books(library, loans, limit)
    if not ranked:
        return "no loans"
    return "\n".join(f"{n:>3}  {book.title}" for book, n in ranked)


def render_overdue(library: Library, today: date) -> str:
    late = overdue_loans(library.loans, today)
    if not late:
        return "nothing overdue"
    lines = []
    for loan in late:
        who = library.members[loan.member_id]
        what = library.books[loan.book_id]
        fine = format_fine(loan_fine(loan, who, today))
        lines.append(f"{what.title}  {who.name}  {days_late(loan, today)} days  {fine}")
    return "\n".join(lines)


def render_summary(library: Library, today: date) -> str:
    loans = library.loans
    rows = [
        ("books", str(len(library.books))),
        ("members", str(len(library.members))),
        ("loans", str(len(loans))),
        ("out now", str(open_count(loans))),
        ("overdue", str(overdue_count(loans, today))),
        ("holds", str(len(library.holds))),
        ("fines", format_fine(total_fines(library, today))),
        ("value", format_fine(collection_value(library))),
    ]
    return "\n".join(f"{label:<9}{value}" for label, value in rows)


def render_owing(library: Library, today: date) -> str:
    rows = members_owing(library, today)
    if not rows:
        return "no fines"
    return "\n".join(f"{member.name}  {format_fine(cents)}" for member, cents in rows)


def render_genres(library: Library, loans: Sequence[Loan]) -> str:
    counts = genre_counts(library, loans)
    if not counts:
        return "no loans"
    return "\n".join(f"{genre}  {n}" for genre, n in counts.items())


def render_holds(library: Library) -> str:
    counts = hold_counts(library)
    if not counts:
        return "no holds"
    return "\n".join(
        f"{library.books[book_id].title}  {n}"
        for book_id, n in counts.items()
        if book_id in library.books
    )
