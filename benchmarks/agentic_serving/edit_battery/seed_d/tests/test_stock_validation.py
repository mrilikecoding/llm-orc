# mypy: ignore-errors
from __future__ import annotations

import pytest
from stock_helpers import make_bin, make_item
from stockroom.errors import InvalidRecordError
from stockroom.validation import validate_bin, validate_item, validate_quantity


def test_a_good_item_comes_back_unchanged() -> None:
    item = make_item()
    assert validate_item(item) is item


def test_every_problem_with_an_item_is_reported_together() -> None:
    bad = make_item(sku=" ", name="", category="frozen", unit_cost_cents=-1)
    with pytest.raises(InvalidRecordError) as caught:
        validate_item(bad)
    message = str(caught.value)
    for part in ("sku is empty", "name is empty", "frozen", "unit cost is negative"):
        assert part in message


def test_bins_need_a_code_and_a_positive_capacity() -> None:
    assert validate_bin(make_bin()).code == "A1"
    with pytest.raises(InvalidRecordError, match="bin code is empty"):
        validate_bin(make_bin(code=""))
    with pytest.raises(InvalidRecordError, match="capacity"):
        validate_bin(make_bin(capacity=-5))


def test_quantities_must_be_positive() -> None:
    assert validate_quantity(3) == 3
    with pytest.raises(InvalidRecordError):
        validate_quantity(0)
