# mypy: ignore-errors
from __future__ import annotations

from datetime import date

from lend_helpers import make_book, make_library
from lending import catalog


def _books() -> list:
    return list(make_library().books.values())


def test_sort_title_ignores_a_leading_article() -> None:
    assert catalog.sort_title("The Hobbit") == "hobbit"
    assert catalog.sort_title("  A  Wizard of Earthsea") == "wizard of earthsea"
    assert catalog.sort_title("Another Country") == "another country"
    titles = [b.title for b in catalog.sorted_by_title(_books())]
    assert titles[:3] == ["Cooking Basics", "Dune", "Emma"]


def test_search_looks_at_title_author_and_tags() -> None:
    books = _books()
    assert [b.title for b in catalog.search(books, "dune")] == ["Dune"]
    assert [b.title for b in catalog.search(books, "Austen")] == ["Emma"]
    assert [b.title for b in catalog.search(books, "classic")] == ["Dune", "Emma"]
    assert catalog.search(books, "   ") == []


def test_filters() -> None:
    books = _books()
    assert [b.book_id for b in catalog.by_genre(books, "SciFi")] == ["B001", "B004"]
    assert len(catalog.published_between(books, 1960, 1990)) == 3
    assert [b.title for b in catalog.cheaper_than(books, 1000)] == ["Emma"]
    assert [b.title for b in catalog.with_tags(books, ["classic"])] == ["Dune", "Emma"]


def test_sorting_helpers() -> None:
    books = _books()
    assert catalog.sorted_by_year(books)[0].title == "Emma"
    assert catalog.sorted_by_year(books, newest_first=True)[0].title == "Cooking Basics"
    assert catalog.sorted_by_price(books, dearest_first=True)[0].price_cents == 2500
    assert catalog.sorted_by_author(books)[0].author == "Jane Austen"


def test_listings_and_groups() -> None:
    books = _books()
    assert catalog.genres(books) == ["cooking", "fantasy", "fiction", "scifi"]
    assert catalog.authors(books)[0] == "Jane Austen"
    groups = catalog.group_by_decade(books)
    assert list(groups) == ["1810s", "1930s", "1960s", "1980s", "2010s"]
    assert [b.title for b in groups["1960s"]] == ["Dune", "A Wizard of Earthsea"]
    assert catalog.initial_counts(books) == dict.fromkeys("CDEHNW", 1)


def test_extremes_and_spans() -> None:
    books = _books()
    assert catalog.oldest(books).title == "Emma"
    assert catalog.dearest(books).title == "Cooking Basics"
    assert catalog.year_span(books) == (1815, 2015)
    assert catalog.price_range(books) == (900, 2500)
    assert catalog.year_span([]) is None
    assert catalog.replacement_value(books) == 8200


def test_duplicates_and_labels() -> None:
    books = [*_books(), make_book("B099", "DUNE", "frank herbert")]
    groups = catalog.find_duplicates(books)
    assert [[b.book_id for b in g] for g in groups] == [["B001", "B099"]]
    assert catalog.shelf_label(books[0]) == "SCI-HER-1965"
    assert catalog.shelf_label(make_book(genre="", author="")) == "GEN-UNK-1965"


def test_similar_books_never_include_the_book_itself() -> None:
    books = _books()
    similar = catalog.similar_books(books[0], books, limit=2)
    assert books[0] not in similar
    assert similar[0].title == "Neuromancer"


def test_paging() -> None:
    items = [make_book(f"B{n:03d}", f"Book {n:02d}") for n in range(1, 24)]
    assert len(catalog.paginate(items, 1)) == 10
    assert len(catalog.paginate(items, 3)) == 3
    assert catalog.paginate(items, 4) == []
    assert catalog.paginate(items, 0) == []
    assert catalog.page_count(23) == 3
    assert catalog.page_count(0) == 0


def test_availability_follows_the_loans() -> None:
    library = make_library()
    titles = [b.title for b in catalog.available_books(library)]
    assert "A Wizard of Earthsea" not in titles
    assert "Dune" in titles
    assert catalog.search_available(library, "earthsea") == []
    assert [b.title for b in catalog.available_in_genre(library, "fantasy")] == [
        "The Hobbit"
    ]


def test_suggestions_are_like_what_the_member_borrowed() -> None:
    library = make_library()
    picks = catalog.suggestions_for(library, library.loans, "M003")
    assert picks
    assert all(b.book_id != "B004" for b in picks)
    assert catalog.published_within([make_book(year=2020)], date(2024, 1, 1), 5)
