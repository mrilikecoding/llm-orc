# mypy: ignore-errors
from __future__ import annotations

import pytest
from stock_helpers import make_item
from stockroom.counts import (
    describe_count,
    shortfall,
    surplus,
    unit_writeoff,
    writeoff_cents,
)
from stockroom.money import format_money, plain_amount, to_cents


def test_to_cents_rounds_half_to_even() -> None:
    assert to_cents("$1.50") == 150
    assert to_cents("2") == 200
    assert to_cents("0.125") == 12
    assert to_cents("0.135") == 14
    with pytest.raises(ValueError, match="not an amount"):
        to_cents("a lot")


def test_money_formats() -> None:
    assert format_money(123456) == "$1,234.56"
    assert format_money(5) == "$0.05"
    assert format_money(-250) == "-$2.50"
    assert plain_amount(150) == "1.50"
    assert plain_amount(-7) == "-0.07"


def test_shortfall_and_surplus_are_the_two_sides_of_a_count() -> None:
    assert shortfall(10, 4) == 6
    assert shortfall(10, 12) == 0
    assert surplus(10, 12) == 2
    assert surplus(10, 4) == 0


@pytest.mark.parametrize(
    ("category", "cents"), [("standard", 450), ("perishable", 450), ("bulky", 225)]
)
def test_the_unit_writeoff_depends_on_the_category(category: str, cents: int) -> None:
    assert unit_writeoff(make_item(category=category, unit_cost_cents=450)) == cents


def test_a_writeoff_is_the_missing_units_times_the_unit_writeoff() -> None:
    item = make_item(unit_cost_cents=450)
    assert writeoff_cents(item, 15, 10) == 2250
    assert writeoff_cents(item, 15, 15) == 0
    assert writeoff_cents(item, 15, 20) == 0


def test_a_bulky_item_is_written_off_at_half_cost() -> None:
    item = make_item(category="bulky", unit_cost_cents=2200)
    assert writeoff_cents(item, 10, 4) == 6600


def test_describe_count() -> None:
    item = make_item(name="Work Gloves", unit_cost_cents=450)
    assert (
        describe_count(item, 15, 10) == "Work Gloves: 5 units short, written off $22.50"
    )
    assert describe_count(item, 15, 15) == "Work Gloves: no shortfall"
