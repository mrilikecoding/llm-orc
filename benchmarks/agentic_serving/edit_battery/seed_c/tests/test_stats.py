# mypy: ignore-errors
from __future__ import annotations

from datetime import date

import pytest
from lend_helpers import make_library
from lending import stats

TODAY = date(2024, 6, 20)


def _done() -> list:
    return stats.returned_loans(make_library().loans)


def test_selections() -> None:
    loans = make_library().loans
    assert [x.loan_id for x in stats.open_loans(loans)] == [5, 6]
    assert stats.returned_count(loans) == 5
    assert stats.open_count(loans) == 2
    assert [x.loan_id for x in stats.loans_for_member(loans, "M003")] == [4]
    assert [x.loan_id for x in stats.loans_for_book(loans, "B002")] == [2, 7]


def test_lateness_counts() -> None:
    loans = make_library().loans
    assert [x.loan_id for x in stats.late_returned_loans(loans)] == [7]
    assert stats.late_count(loans) == 1
    assert stats.average_days_late(loans) == 7.0
    assert [x.loan_id for x in stats.overdue_loans(loans, TODAY)] == [5, 6]
    assert [x.loan_id for x in stats.overdue_loans(loans, date(2024, 6, 12))] == [5]
    assert stats.due_soon(loans, date(2024, 6, 8), days=3)[0].loan_id == 5


def test_monthly_quarterly_and_yearly_circulation() -> None:
    done = _done()
    assert stats.monthly_circulation(done) == {"2024-03": 2, "2024-04": 3}
    assert stats.quarterly_circulation(done) == {"2024-Q1": 2, "2024-Q2": 3}
    assert stats.yearly_circulation(done) == {"2024": 5}


def test_busiest_month_and_growth() -> None:
    done = _done()
    assert stats.busiest_month(done) == "2024-04"
    assert stats.quietest_month(done) == "2024-03"
    assert stats.month_over_month(done) == {"2024-04": 1}
    assert stats.busiest_month([]) is None


def test_filled_months_include_empty_ones() -> None:
    filled = stats.circulation_filled(_done(), date(2024, 2, 1), date(2024, 5, 31))
    assert filled == {"2024-02": 0, "2024-03": 2, "2024-04": 3, "2024-05": 0}


def test_render_circulation() -> None:
    assert stats.render_circulation(_done()) == "2024-03  2\n2024-04  3"
    assert stats.render_circulation([]) == "no loans"


def test_popular_books_break_ties_by_title() -> None:
    library = make_library()
    ranked = stats.popular_books(library, library.loans, limit=3)
    assert [(b.title, n) for b, n in ranked] == [
        ("The Hobbit", 2),
        ("A Wizard of Earthsea", 1),
        ("Cooking Basics", 1),
    ]


def test_genre_and_author_counts() -> None:
    library = make_library()
    assert stats.genre_counts(library, library.loans) == {
        "cooking": 1,
        "fantasy": 3,
        "fiction": 1,
        "scifi": 2,
    }
    assert stats.popular_genre(library, library.loans) == "fantasy"
    assert stats.never_borrowed(library, library.loans) == []


def test_members() -> None:
    library = make_library()
    top = stats.top_borrowers(library, library.loans, limit=2)
    assert [(m.name, n) for m, n in top] == [("Ana Diaz", 3), ("Ben Okafor", 3)]
    assert [m.name for m in stats.members_without_loans(library, library.loans)] == [
        "Dev Rao"
    ]
    assert stats.member_kind_counts(library) == {"adult": 2, "junior": 1, "senior": 1}
    assert [m.name for m in stats.new_members(library, "2024-03")] == ["Cara Lind"]
    assert [m.name for m in stats.inactive_members(library)] == ["Dev Rao"]


def test_durations() -> None:
    done = _done()
    assert stats.average_loan_days(done) == pytest.approx(13.4)
    assert stats.median_loan_days(done) == 10.0
    assert stats.average_loan_days([]) == 0.0
    assert stats.renewal_counts(done) == {0: 5}
    assert stats.renewal_rate([]) == 0.0


def test_fines_follow_the_loans() -> None:
    library = make_library()
    assert stats.fines_by_member(library, TODAY) == {"M001": 250, "M002": 120}
    assert stats.total_fines(library, TODAY) == 370
    owing = stats.members_owing(library, TODAY)
    assert [(m.name, c) for m, c in owing] == [("Ana Diaz", 250), ("Ben Okafor", 120)]
    assert stats.fines_by_kind(library, TODAY) == {"adult": 250, "junior": 120}


def test_holds() -> None:
    library = make_library()
    assert stats.hold_counts(library) == {}
    assert stats.longest_queue(library) is None
    assert stats.render_holds(library) == "no holds"


def test_collection_numbers() -> None:
    library = make_library()
    assert stats.collection_value(library) == 8200
    assert stats.value_on_loan(library) == 3500
    assert stats.books_on_loan_count(library) == 2
    assert stats.utilization(library) == pytest.approx(2 / 6)


def test_summary_text_uses_dollars() -> None:
    text = stats.render_summary(make_library(), TODAY)
    assert "books    6" in text
    assert "overdue  2" in text
    assert "fines    $3.70" in text
    assert "value    $82.00" in text


def test_render_overdue_lists_the_days_and_the_fine() -> None:
    text = stats.render_overdue(make_library(), TODAY)
    assert "A Wizard of Earthsea  Ana Diaz  10 days  $2.50" in text
    assert "Cooking Basics  Ben Okafor  5 days  $0.50" in text
    assert stats.render_overdue(make_library(), date(2024, 5, 21)) == "nothing overdue"
