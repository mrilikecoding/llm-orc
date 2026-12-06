"""Finding and arranging books: search, filters, sorting, grouping and labels."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from datetime import date

from .inventory import is_on_loan
from .models import Book, Library, Loan

# ------------------------------------------------------------------ text helpers

_LEADING_WORDS = ("the ", "a ", "an ")


def normalize(text: str) -> str:
    """Lower case with single spaces, for comparing and searching."""
    return " ".join(text.lower().split())


def sort_title(title: str) -> str:
    """A title as it files: lower case, without a leading article."""
    text = normalize(title)
    for word in _LEADING_WORDS:
        if text.startswith(word):
            return text[len(word) :]
    return text


def author_surname(author: str) -> str:
    """The last word of an author's name, lower case."""
    parts = normalize(author).split(" ")
    return parts[-1] if parts and parts[-1] else ""


def title_initial(title: str) -> str:
    """The first letter a title files under, upper case ("#" for a digit)."""
    text = sort_title(title)
    if not text:
        return "#"
    first = text[0]
    return first.upper() if first.isalpha() else "#"


# ------------------------------------------------------------------ matching


def matches_title(book: Book, text: str) -> bool:
    return normalize(text) in normalize(book.title)


def matches_author(book: Book, text: str) -> bool:
    return normalize(text) in normalize(book.author)


def matches_tag(book: Book, tag: str) -> bool:
    return normalize(tag) in {normalize(t) for t in book.tags}


def matches_any(book: Book, text: str) -> bool:
    """Title, author or tag contains the text."""
    return (
        matches_title(book, text)
        or matches_author(book, text)
        or matches_tag(book, text)
    )


# ------------------------------------------------------------------ filters


def search(books: Iterable[Book], text: str) -> list[Book]:
    """Books matching the text in title, author or tag, in title order."""
    if not normalize(text):
        return []
    found = [b for b in books if matches_any(b, text)]
    return sorted(found, key=lambda b: (sort_title(b.title), b.book_id))


def search_title(books: Iterable[Book], text: str) -> list[Book]:
    found = [b for b in books if matches_title(b, text)]
    return sorted(found, key=lambda b: (sort_title(b.title), b.book_id))


def search_author(books: Iterable[Book], text: str) -> list[Book]:
    found = [b for b in books if matches_author(b, text)]
    return sorted(found, key=lambda b: (sort_title(b.title), b.book_id))


def by_genre(books: Iterable[Book], genre: str) -> list[Book]:
    return [b for b in books if normalize(b.genre) == normalize(genre)]


def by_author(books: Iterable[Book], author: str) -> list[Book]:
    return [b for b in books if normalize(b.author) == normalize(author)]


def by_tag(books: Iterable[Book], tag: str) -> list[Book]:
    return [b for b in books if matches_tag(b, tag)]


def published_between(books: Iterable[Book], first: int, last: int) -> list[Book]:
    """Books with a year from ``first`` to ``last``, both included."""
    return [b for b in books if first <= b.year <= last]


def published_before(books: Iterable[Book], year: int) -> list[Book]:
    return [b for b in books if b.year < year]


def published_after(books: Iterable[Book], year: int) -> list[Book]:
    return [b for b in books if b.year > year]


def cheaper_than(books: Iterable[Book], cents: int) -> list[Book]:
    return [b for b in books if b.price_cents < cents]


def dearer_than(books: Iterable[Book], cents: int) -> list[Book]:
    return [b for b in books if b.price_cents > cents]


def with_tags(books: Iterable[Book], tags: Sequence[str]) -> list[Book]:
    """Books that carry every one of the tags."""
    return [b for b in books if all(matches_tag(b, t) for t in tags)]


# ------------------------------------------------------------------ sorting


def sorted_by_title(books: Iterable[Book]) -> list[Book]:
    return sorted(books, key=lambda b: (sort_title(b.title), b.book_id))


def sorted_by_author(books: Iterable[Book]) -> list[Book]:
    return sorted(
        books, key=lambda b: (author_surname(b.author), b.year, sort_title(b.title))
    )


def sorted_by_year(books: Iterable[Book], newest_first: bool = False) -> list[Book]:
    ordered = sorted(books, key=lambda b: (b.year, sort_title(b.title)))
    return list(reversed(ordered)) if newest_first else ordered


def sorted_by_price(books: Iterable[Book], dearest_first: bool = False) -> list[Book]:
    ordered = sorted(books, key=lambda b: (b.price_cents, sort_title(b.title)))
    return list(reversed(ordered)) if dearest_first else ordered


def sorted_by_genre(books: Iterable[Book]) -> list[Book]:
    return sorted(books, key=lambda b: (normalize(b.genre), sort_title(b.title)))


# ------------------------------------------------------------------ listings


def genres(books: Iterable[Book]) -> list[str]:
    """Every genre once, sorted, in the spelling of the first book that has it."""
    seen: dict[str, str] = {}
    for book in books:
        seen.setdefault(normalize(book.genre), book.genre)
    return [seen[key] for key in sorted(seen)]


def authors(books: Iterable[Book]) -> list[str]:
    return sorted({b.author for b in books}, key=lambda a: (author_surname(a), a))


def tags(books: Iterable[Book]) -> list[str]:
    return sorted({normalize(t) for b in books for t in b.tags})


def years(books: Iterable[Book]) -> list[int]:
    return sorted({b.year for b in books})


# ------------------------------------------------------------------ grouping


def _group(books: Iterable[Book], key: Callable[[Book], str]) -> dict[str, list[Book]]:
    groups: dict[str, list[Book]] = defaultdict(list)
    for book in sorted_by_title(books):
        groups[key(book)].append(book)
    return dict(sorted(groups.items()))


def decade_of(year: int) -> int:
    return year - year % 10


def decade_label(year: int) -> str:
    return f"{decade_of(year)}s"


def group_by_genre(books: Iterable[Book]) -> dict[str, list[Book]]:
    return _group(books, lambda b: b.genre)


def group_by_author(books: Iterable[Book]) -> dict[str, list[Book]]:
    return _group(books, lambda b: b.author)


def group_by_decade(books: Iterable[Book]) -> dict[str, list[Book]]:
    return _group(books, lambda b: decade_label(b.year))


def group_by_initial(books: Iterable[Book]) -> dict[str, list[Book]]:
    return _group(books, lambda b: title_initial(b.title))


def initial_counts(books: Iterable[Book]) -> dict[str, int]:
    return {k: len(v) for k, v in group_by_initial(books).items()}


# ------------------------------------------------------------------ extremes


def oldest(books: Iterable[Book]) -> Book | None:
    return min(books, key=lambda b: (b.year, sort_title(b.title)), default=None)


def newest(books: Iterable[Book]) -> Book | None:
    ranked = sorted(books, key=lambda b: (-b.year, sort_title(b.title)))
    return ranked[0] if ranked else None


def cheapest(books: Iterable[Book]) -> Book | None:
    return min(books, key=lambda b: (b.price_cents, sort_title(b.title)), default=None)


def dearest(books: Iterable[Book]) -> Book | None:
    ranked = sorted(books, key=lambda b: (-b.price_cents, sort_title(b.title)))
    return ranked[0] if ranked else None


def year_span(books: Iterable[Book]) -> tuple[int, int] | None:
    """The first and last publication year, or None for no books."""
    all_years = years(books)
    return (all_years[0], all_years[-1]) if all_years else None


def price_range(books: Iterable[Book]) -> tuple[int, int] | None:
    prices = sorted(b.price_cents for b in books)
    return (prices[0], prices[-1]) if prices else None


def replacement_value(books: Iterable[Book]) -> int:
    """What it would cost to replace these books, in cents."""
    return sum(b.price_cents for b in books)


# ------------------------------------------------------------------ quality


def find_duplicates(books: Iterable[Book]) -> list[list[Book]]:
    """Groups of books with the same title and author, ignoring case."""
    seen: dict[tuple[str, str], list[Book]] = defaultdict(list)
    for book in books:
        seen[(normalize(book.title), normalize(book.author))].append(book)
    groups = [sorted(g, key=lambda b: b.book_id) for g in seen.values() if len(g) > 1]
    return sorted(groups, key=lambda g: g[0].book_id)


def untagged(books: Iterable[Book]) -> list[Book]:
    return [b for b in books if not b.tags]


def missing_price(books: Iterable[Book]) -> list[Book]:
    return [b for b in books if b.price_cents == 0]


def by_decade(books: Iterable[Book], decade: int) -> list[Book]:
    """Books published in the decade that starts at ``decade`` (1990 for the 1990s)."""
    return [b for b in books if decade_of(b.year) == decade]


def titles_starting_with(books: Iterable[Book], letter: str) -> list[Book]:
    wanted = letter.strip().upper()[:1]
    return [b for b in sorted_by_title(books) if title_initial(b.title) == wanted]


def author_book_counts(books: Iterable[Book]) -> dict[str, int]:
    return {a: len(v) for a, v in group_by_author(books).items()}


def genre_book_counts(books: Iterable[Book]) -> dict[str, int]:
    return {g: len(v) for g, v in group_by_genre(books).items()}


def most_written_author(books: Iterable[Book]) -> str | None:
    """The author with the most books; the name that sorts first wins a tie."""
    counts = author_book_counts(books)
    if not counts:
        return None
    return max(sorted(counts), key=lambda a: counts[a])


def average_year(books: Sequence[Book]) -> float:
    return sum(b.year for b in books) / len(books) if books else 0.0


# ------------------------------------------------------------------ cards


def book_card(book: Book) -> str:
    """Three lines for a book: title and author, genre and year, label."""
    tag_text = ", ".join(sorted(book.tags)) or "no tags"
    return (
        f"{book.title} by {book.author}\n"
        f"{book.genre}, {book.year} ({tag_text})\n"
        f"{shelf_label(book)}"
    )


def catalog_lines(books: Iterable[Book]) -> list[str]:
    """One line per book in title order: id, title, author."""
    return [f"{b.book_id}  {b.title} - {b.author}" for b in sorted_by_title(books)]


# ------------------------------------------------------------------ labels


def shelf_label(book: Book) -> str:
    """A spine label: three letters of genre and of surname, then the year.

    "Fiction", "Orwell", 1949 gives "FIC-ORW-1949".
    """
    genre = normalize(book.genre).replace(" ", "")[:3].upper() or "GEN"
    surname = author_surname(book.author)[:3].upper() or "UNK"
    return f"{genre}-{surname}-{book.year}"


def labels(books: Iterable[Book]) -> dict[str, str]:
    return {b.book_id: shelf_label(b) for b in sorted_by_title(books)}


# ------------------------------------------------------------------ similarity


def similarity(a: Book, b: Book) -> int:
    """A rough score of how alike two books are: genre, author, tags, decade."""
    score = 0
    if normalize(a.genre) == normalize(b.genre):
        score += 3
    if normalize(a.author) == normalize(b.author):
        score += 4
    score += len({normalize(t) for t in a.tags} & {normalize(t) for t in b.tags})
    if decade_of(a.year) == decade_of(b.year):
        score += 1
    return score


def similar_books(book: Book, books: Iterable[Book], limit: int = 5) -> list[Book]:
    """The books most like this one, never the book itself, best first."""
    scored = [(similarity(book, other), other) for other in books if other != book]
    ranked = sorted(
        (pair for pair in scored if pair[0] > 0),
        key=lambda pair: (-pair[0], sort_title(pair[1].title)),
    )
    return [other for _, other in ranked[:limit]]


# ------------------------------------------------------------------ paging


def paginate(items: Sequence[Book], page: int, size: int = 10) -> list[Book]:
    """One page of a listing; pages count from 1 and an empty page is []."""
    if page < 1 or size < 1:
        return []
    start = (page - 1) * size
    return list(items[start : start + size])


def page_count(total: int, size: int = 10) -> int:
    if total <= 0 or size < 1:
        return 0
    return (total + size - 1) // size


# ------------------------------------------------------------------ with loans


def available_books(library: Library) -> list[Book]:
    """Books on the shelf right now, in title order."""
    return sorted_by_title(
        b for b in library.books.values() if not is_on_loan(library.loans, b.book_id)
    )


def search_available(library: Library, text: str) -> list[Book]:
    on_shelf = {b.book_id for b in available_books(library)}
    return [b for b in search(library.books.values(), text) if b.book_id in on_shelf]


def available_in_genre(library: Library, genre: str) -> list[Book]:
    return by_genre(available_books(library), genre)


def suggestions_for(
    library: Library, loans: Iterable[Loan], member_id: str, limit: int = 5
) -> list[Book]:
    """Books on the shelf that are like ones this member borrowed, not yet read."""
    mine = [loan for loan in loans if loan.member_id == member_id]
    read = {loan.book_id for loan in mine}
    liked = [library.books[b] for b in sorted(read) if b in library.books]
    scores: dict[str, int] = defaultdict(int)
    for book in available_books(library):
        if book.book_id in read:
            continue
        scores[book.book_id] = sum(similarity(book, other) for other in liked)
    ranked = sorted(
        (b for b in available_books(library) if scores.get(b.book_id, 0) > 0),
        key=lambda b: (-scores[b.book_id], sort_title(b.title)),
    )
    return ranked[:limit]


def published_within(books: Iterable[Book], today: date, years_back: int) -> list[Book]:
    """Books published within the last ``years_back`` years of today."""
    return [b for b in books if b.year >= today.year - years_back]
